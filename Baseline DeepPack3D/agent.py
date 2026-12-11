import glob
import json
import os
import pickle
import tempfile
import time
import zlib
import numpy as np

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import LeakyReLU, Lambda, Conv2D, GlobalAveragePooling2D, Flatten, Dense, MaxPooling2D, Conv2DTranspose, RepeatVector, Reshape, concatenate, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.initializers import orthogonal

from env import *
import collections, itertools


# Replay transitions hold full Python states (~60 KB each in RAM); stored zlib-compressed they take ~3.5 KB
def pack_transition(transition):
    return zlib.compress(pickle.dumps(transition, protocol=pickle.HIGHEST_PROTOCOL), 1)


def unpack_transition(packed):
    return pickle.loads(zlib.decompress(packed))


def q_net(k=1):
    weight_decay = 0.0005
    hmap_in = Input((32, 32, 1))
    amap_in = Input((32, 32, 1))
    imap_in = Input((k, 3))
    imap_x = Flatten()(imap_in)
    const_in = Input((32, 32, 1))
    
    x = concatenate([hmap_in, amap_in, const_in], axis=-1)
    
    x = Conv2D(64, 11, strides=1, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    x = BatchNormalization()(x)
    x = Conv2D(128, 9, strides=1, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256, 7, strides=1, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    x = BatchNormalization()(x)
    x = Conv2D(512, 5, strides=1, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    x = BatchNormalization()(x)
    x = Conv2D(1024, 3, strides=1, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(2048, 2, strides=1, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    x = BatchNormalization()(x)
    
    x = GlobalAveragePooling2D()(x)
    
    emb = Dense(256, kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(imap_x)
    
    x = concatenate([x, emb], axis=-1)
    
    x = Dense(1000, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    
    x = Dense(100, activation='relu', kernel_regularizer=l2(weight_decay), kernel_initializer='he_uniform')(x)
    
    x = Dense(1, activation='linear')(x)
    
    outputs = x
    model = Model([const_in, hmap_in, amap_in, imap_in], outputs)
    return model

class Agent:
    def __init__(self, env=MultiBinPackerEnv(n_bins=2, max_bins=-1, size=(32, 32, 32), k=10, verbose=True), train=True, verbose=True, visualize=False, batch_size=32):
        self.env = env
        
        self.gamma = 0.95
        
        self.eps = 1.0
        self.eps_min = 0.05
        self.eps_decay = 0.99
        
        self.ep_history = []
        # Per-episode runtime, item-order seed and item-order hash, aligned with ep_history
        self.ep_meta = []

        self.warmup_epochs = 20
        self.warmup_lr = 1e-5
        self.learning_rate = 1e-3
        self.lr_min = 1e-5
        self.lr_drop = 10000
        self.epoch = 0
        self.update_epochs = 10

        self.batch_size = batch_size
        
        self.__train = train

        self.verbose = verbose
        self.visualize = visualize
        
        if self.__train:
            self.q_net = q_net(k=env.k - 1)
            self.q_net_target = q_net(k=env.k - 1)
            self.q_optimizer = tf.keras.optimizers.Adam(learning_rate=self.warmup_lr)
            self.memory = collections.deque(maxlen=1000000)
            # Transitions added since the last checkpoint; stays None unless a caller wants checkpoints
            self.new_transitions = None
        else:
            self.q_net = None
            self.q_net_target = None
            self.q_optimizer = None
            self.memory = None
    
    def select(self, state):
        items, h_maps, actions = state
        action_space = indices(actions)
        
#         print('actions: ', len(action_space))
        
        r = np.random.random()
        if r < self.eps:
            action = action_space[np.random.choice(len(action_space))]
        else:
            q = self.Q(state)
            action = action_space[np.argmax(q)]
            r = np.max(q)
            
        return action, r

    @staticmethod
    def _resize_map(height_map, size=(32, 32)):
        """Resize a 2D map, or a stack of them along axis 0, to the network's input size."""
        if height_map.shape[-2:] == size:
            return height_map
        resized = tf.image.resize(
            height_map[..., np.newaxis], size, method='bilinear')
        return resized.numpy()[..., 0]
    
    def Q_inputs(self, state, action=None):
        W, H, D = self.env.size
        
        items, h_maps, actions = state
        if action is None:
            action_space = indices(actions)
        else:
            i, j, k = action
            action_space = [(i, j, k)]
            
        imaps = [self.env.i_map(i, items) for i in range(len(self.env.packers))]
            
        hmap_in = []
        amap_in = []
        imap_in = []
        
        # item, bin, rotation_placement
        for i, j, k in action_space:
            _, (x, y, z), (w, h, d), _ = actions[i][j][k]
            amap = self.env.p_map(j, (x, y, z, w, h, d))
            amap = np.where(amap == 0, h_maps[j], y + h) / H

            hmap = np.full(h_maps[j].shape, np.amax(amap))

            imap = imaps[j][np.arange(len(items)) != i]
#             print(hmap, amap, imap)

            hmap_in.append(hmap)
            amap_in.append(amap)
            imap_in.append(imap)
            
        hmap_in, amap_in, imap_in = map(np.asarray, (hmap_in, amap_in, imap_in))
        hmap_in = self._resize_map(hmap_in)[..., None]
        amap_in = self._resize_map(amap_in)[..., None]
        const_in = np.ones(hmap_in.shape)
        
        return [const_in, hmap_in, amap_in, imap_in]
    
    def Q(self, state, action=None):
        const_in, hmap_in, amap_in, imap_in = self.Q_inputs(state, action)
        
        batch_size = self.batch_size
        sections = np.cumsum([self.batch_size] * int(np.ceil(const_in.shape[0] / batch_size) - 1))
        batches = map(lambda data: map(lambda x: x.copy(), np.split(data, sections, axis=0)), (const_in, hmap_in, amap_in, imap_in))
        
        outputs = []
        for const_in, hmap_in, amap_in, imap_in in zip(*batches):
            # print(const_in.shape)
            q = self.q_net([const_in, hmap_in, amap_in, imap_in])
#             print('const_in.shape')
            outputs.append(q)
        q = np.concatenate(outputs, axis=0)
#         print(q.shape)
        return q

    def lr_scheduler(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.warmup_lr
        else:
            lr = self.learning_rate * (0.5 ** (epoch / self.lr_drop))
        return max(self.lr_min, lr)

    @staticmethod
    def _atomic_write(path, write):
        """Write a file through a temporary name so a crash never leaves a half-written checkpoint file."""
        fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path) or '.', suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                write(f)
            os.replace(tmp_path, path)
        except BaseException:
            os.unlink(tmp_path)
            raise

    def save_checkpoint(self, folder, iteration):
        """Write everything needed to resume after `iteration`: both networks, the optimizer, the step counter and
        the transitions added since the previous checkpoint. The replay buffer is saved as one small file per
        iteration instead of rewriting the whole buffer, which grows to tens of GB. agent_state.json is written last."""
        os.makedirs(os.path.join(folder, 'agent_memory'), exist_ok=True)
        if self.new_transitions is not None:
            self._atomic_write(
                os.path.join(folder, 'agent_memory', f'iteration_{iteration:04d}.pkl'),
                lambda f: pickle.dump(self.new_transitions, f, protocol=pickle.HIGHEST_PROTOCOL))
            self.new_transitions.clear()
        for name, net in (('agent.h5', self.q_net), ('agent_target.h5', self.q_net_target)):
            tmp_path = os.path.join(folder, 'tmp_' + name)
            net.save(tmp_path)
            os.replace(tmp_path, os.path.join(folder, name))
        self._atomic_write(
            os.path.join(folder, 'agent_optimizer.npz'),
            lambda f: np.savez(f, *[v.numpy() for v in self.q_optimizer.variables]))
        self._atomic_write(
            os.path.join(folder, 'agent_state.json'),
            lambda f: f.write(json.dumps({'iteration': iteration, 'epoch': self.epoch}).encode()))

    def load_memory_chunks(self, folder, last_iteration):
        """Append the replay chunks saved up to `last_iteration` to self.memory (in iteration order) and return how
        many files were read. Files of an iteration interrupted after the last completed one are ignored."""
        chunks = []
        for path in glob.glob(os.path.join(folder, 'agent_memory', 'iteration_*.pkl')):
            iteration = int(os.path.basename(path)[len('iteration_'):-len('.pkl')])
            if iteration <= last_iteration:
                chunks.append((iteration, path))
        for _, path in sorted(chunks):
            with open(path, 'rb') as f:
                chunk = pickle.load(f)
            # Chunks saved before compression hold raw transitions; compress them one at a time to bound peak RAM
            for i, transition in enumerate(chunk):
                self.memory.append(transition if isinstance(transition, bytes) else pack_transition(transition))
                chunk[i] = None
            del chunk
        return len(chunks)

    def load_checkpoint(self, folder):
        """Restore a checkpoint written by save_checkpoint and return its state ({'iteration', 'epoch'}).
        The restored optimizer's learning rate takes precedence over the one the schedule would give."""
        state_path = os.path.join(folder, 'agent_state.json')
        if not os.path.exists(state_path):
            raise FileNotFoundError(f'Cannot continue: no checkpoint found at {state_path}')
        with open(state_path) as f:
            state = json.load(f)

        self.q_net = tf.keras.models.load_model(os.path.join(folder, 'agent.h5'), compile=False)
        self.q_net_target = tf.keras.models.load_model(os.path.join(folder, 'agent_target.h5'), compile=False)
        self.epoch = int(state['epoch'])
        n_files = self.load_memory_chunks(folder, state['iteration'])
        print(f'Loaded {len(self.memory)} transitions from {n_files} files in {folder}')

        optimizer_path = os.path.join(folder, 'agent_optimizer.npz')
        loaded = False
        if os.path.exists(optimizer_path):
            # Slot variables only exist once the optimizer is built against the network it trains
            self.q_optimizer.build(self.q_net_target.trainable_variables)
            variables = self.q_optimizer.variables
            with np.load(optimizer_path) as saved:
                values = [saved[f'arr_{i}'] for i in range(len(saved.files))]
            if len(values) == len(variables) and all(v.shape == tuple(var.shape) for v, var in zip(values, variables)):
                for var, value in zip(variables, values):
                    var.assign(value)
                # The schedule reassigns the rate after every step, so rebase it to keep decaying from the restored rate
                self.learning_rate = float(self.q_optimizer.learning_rate.numpy()) / 0.5 ** (self.epoch / self.lr_drop)
                loaded = True
            else:
                print(f'Optimizer file {optimizer_path} does not match the model.  starting with a fresh optimizer')
        if not loaded:
            self.q_optimizer.learning_rate.assign(self.lr_scheduler(self.epoch))
        print(f'Resuming at step {self.epoch}, lr={float(self.q_optimizer.learning_rate.numpy()):.2e} '
              f'({"restored from the optimizer file" if loaded else "calculated from the schedule"})')
        return state
            
    def train(self, history):
        q_inputs = []
        q_targets = []
        
        for state, action, next_state, reward, done in history:
            const_in, hmap_in, amap_in, imap_in = self.Q_inputs(state, action)
            q_inputs.append([const_in[0], hmap_in[0], amap_in[0], imap_in[0]])
            if done:
                q_target = reward
            else:
#                 print(np.amax(self.Q(next_state)))
                q_target = reward + self.gamma * np.amax(self.Q(next_state))
#                 print(q_target)
            q_targets.append([q_target])
            
        const_in, hmap_in, amap_in, imap_in = zip(*q_inputs)
        q_inputs = [np.asarray(const_in), np.asarray(hmap_in), np.asarray(amap_in), np.asarray(imap_in)]
        q_targets = np.asarray(q_targets)
#         print('q_targets', q_targets)
#         print([result for result in map(lambda inps: (inps.shape, np.amin(inps), np.amax(inps), np.mean(inps)), q_inputs)], q_targets)
        return self.fit(q_inputs, q_targets)
    
    def fit(self, q_inputs, q_targets):
        with tf.GradientTape() as tape:
#             print(q_inputs)
            q = self.q_net_target(q_inputs)
            # print(tf.keras.losses.MeanSquaredError()(q_targets, q))
            loss = tf.reduce_mean(tf.square(q_targets - q))
            loss = tf.keras.losses.MeanSquaredError()(q_targets, q)
#             print('q', q)
#             print('loss', loss)
            
#         print(list(zip(q, q_targets)))
        grad = tape.gradient(loss, self.q_net_target.trainable_variables)
        
#         gradient clipping
#         if self.epoch < self.warmup_epochs:
#             grad = [tf.clip_by_value(value, -1e-5, 1e-5) for value in grad]
        
        self.q_optimizer.apply_gradients(zip(grad, self.q_net_target.trainable_variables))
        
        self.q_optimizer.learning_rate.assign(self.lr_scheduler(self.epoch))
        
        self.epoch += 1
    
#         print([a * 0.5 + b * (1 - 0.5) for a, b in zip(self.q_net.get_weights(), self.q_net_target.get_weights())])
        if self.epoch % self.update_epochs == 0:
            print('update')
            self.q_net.set_weights([a * 0.5 + b * (1 - 0.5) for a, b in zip(self.q_net.get_weights(), self.q_net_target.get_weights())])
        return loss
    
    def run(self, max_ep=1, verbose=False, train=None, unity_evaluator=None, ep_offset=0, item_seed=None):
        if train is None:
            train = self.__train
            
        iters = (i for i, _ in enumerate(iter(bool, True))) if max_ep == -1 else range(max_ep)

        for ep in iters:
            if verbose:
                print(f'ep {ep}:')
                
            episode_start = time.time()
            episode_seed = None if item_seed is None else item_seed + ep
            if episode_seed is not None:
                self.env.conveyor.episode_seed = episode_seed
            state = self.env.reset()
            ep_reward = 0
            items_packed = 0
            ep_placements = []
            
            history = []
            
            for step in itertools.count():
                if verbose:
                    print(f'\nstep {step}')
                    
                items, h_map, actions = state
                if len(actions) == 0: raise Exception('0 actions')
                action, r = self.select(state)
                
                if verbose:
                    print(f'possible actions: {len(actions)}')
                    print(f'action: {action}')
                    print(f'placement: {actions[action[0]][action[1]][action[2]]}')
                
                placement = actions[action[0]][action[1]][action[2]]
                yield placement

                bin_index, (x, y, z), (w, h, d), _ = placement
                # The padded y drifts 0.5 per layer; physics gets a constant one-v_pad drop instead
                release_y = self.env.release_height(bin_index, x, z, w, d)
                
                next_state, reward, done = self.env.step(action)

                if unity_evaluator is not None:
                    ep_placements.append({
                        'bin': int(bin_index),
                        'x': round(float(x), 3),
                        'y': round(release_y, 3),
                        'z': round(float(z), 3),
                        'w': round(float(w), 3),
                        'h': round(float(h), 3),
                        'd': round(float(d), 3),
                    })
                items_packed += 1
                
                history.append((state, action, next_state, reward, done))
                
                if self.visualize:
                    for i, packer in enumerate(self.env.packers):
                        packer.render().savefig(f'./outputs/{ep}_{step}_{i}.jpg')
                    
                ep_reward += reward
                if done:
                    break
                state = next_state
                
            loss = None
            if train:
                packed = [pack_transition(transition) for transition in history]
                self.memory.extend(packed)
                if self.new_transitions is not None:
                    self.new_transitions.extend(packed)
                if len(self.memory) > 1000:
                    print('update model')
                    history = [unpack_transition(self.memory[i]) for i in np.random.choice(len(self.memory), 128)]
                    loss = self.train(history)

            if unity_evaluator is not None and ep_placements:
                unity_evaluator.submit(ep_placements, ep_offset + ep)
            
            self.ep_history.append(([packer.space_utilization() for packer in self.env.used_packers], self.env.used_bins, ep_reward, items_packed))
            self.ep_meta.append({
                'runtime_seconds': time.time() - episode_start,
                'episode_seed': episode_seed,
                'item_order_hash': getattr(self.env.conveyor, 'order_hash', None),
            })
            
            yield None
            
            utils = [round(packer.space_utilization() * 100, 2) for packer in self.env.used_packers]
            if self.verbose: print(f'Episode {ep}, util: {utils}, used bins: {self.env.used_bins}, ep_reward: {ep_reward:.2f}, memory: {len(self.memory) if self.memory is not None else None}, eps: {self.eps:.2f}, loss: {loss}, lr: {self.q_optimizer.learning_rate.numpy() if self.q_optimizer is not None else None}')

class HeuristicAgent:
    def __init__(self, heuristic, env=MultiBinPackerEnv(n_bins=2, max_bins=-1, size=(32, 32, 32), k=10, verbose=True), verbose=True, visualize=False):
        self.env = env
        
        self.heuristic = heuristic
        self.ep_history = []
        # Per-episode runtime, item-order seed and item-order hash, aligned with ep_history
        self.ep_meta = []

        self.verbose = verbose
        self.visualize = visualize
    
    def select(self, state):
        # state = (items, h_map, actions)
        
        items, h_map, actions = state
#         print(len(indices(actions)))
        action = self.heuristic(actions)
            
        return action
    
    def run(self, max_ep=1, verbose=False, unity_evaluator=None, ep_offset=0, item_seed=None):
        iters = (i for i, _ in enumerate(iter(bool, True))) if max_ep == -1 else range(max_ep)
        
        for ep in iters:
            if verbose:
                print(f'ep {ep}:')
                
            episode_start = time.time()
            episode_seed = None if item_seed is None else item_seed + ep
            if episode_seed is not None:
                self.env.conveyor.episode_seed = episode_seed
            state = self.env.reset()
            ep_reward = 0
            items_packed = 0
            ep_placements = []
            
            history = []
            
            for step in itertools.count():
                if verbose:
                    print(f'\nstep {step}')
                    
                items, h_map, actions = state
                if len(actions) == 0: raise Exception('0 actions')
                
                action = self.select(state)
                
                if verbose:
                    print(f'action: {action}')
                
                placement = actions[action[0]][action[1]][action[2]]
                bin_index, (x, y, z), (w, h, d), _ = placement
                # The padded y drifts 0.5 per layer; physics gets a constant one-v_pad drop instead
                release_y = self.env.release_height(bin_index, x, z, w, d)
                next_state, reward, done = self.env.step(action)

                if unity_evaluator is not None:
                    ep_placements.append({
                        'bin': int(bin_index),
                        'x': round(float(x), 3),
                        'y': round(release_y, 3),
                        'z': round(float(z), 3),
                        'w': round(float(w), 3),
                        'h': round(float(h), 3),
                        'd': round(float(d), 3),
                    })
                items_packed += 1
                
                history.append((state, action, next_state, reward, done))
                
                if verbose:
                    print(f'actions: {actions}')
                    print(f'reward: {reward}, done: {done}')
                    print(f'placement: {actions[action[0]][action[1]][action[2]]}')
                
                yield placement
                
                ep_reward += reward
                
                if self.visualize:
                    for i, packer in enumerate(self.env.packers):
                        packer.render().savefig(f'./outputs/{ep}_{step}_{i}.jpg')
                        
                if done:
                    break
                
                state = next_state

            if unity_evaluator is not None and ep_placements:
                unity_evaluator.submit(ep_placements, ep_offset + ep)
            
            self.ep_history.append(([packer.space_utilization() for packer in self.env.used_packers], self.env.used_bins, ep_reward, items_packed))
            self.ep_meta.append({
                'runtime_seconds': time.time() - episode_start,
                'episode_seed': episode_seed,
                'item_order_hash': getattr(self.env.conveyor, 'order_hash', None),
            })
            
            yield None
            
            utils = [round(packer.space_utilization() * 100, 2) for packer in self.env.used_packers]
            if self.verbose: print(f'Episode {ep}, util: {utils}, used bins: {self.env.used_bins}, ep_reward: {ep_reward:.2f}')

def bottom_left(actions):
    scores = []
    for i, item in enumerate(actions):
        for j, bin_ in enumerate(item):
            for k, placement in enumerate(bin_):
                item, (x, y, z), (w, h, d), _ = placement
                y = y + h
                x = x + w
                z = z + d
                scores.append(([y, x, z, i, j, k], [i, j, k]))
        
    indices = sorted(range(len(scores)), key=lambda i: scores[i][0])
    return scores[indices[0]][1]

def best_short_side_fit(actions):
    scores = []
    for i, item in enumerate(actions):
        for j, bin_ in enumerate(item):
            for k, placement in enumerate(bin_):
                item, (x, y, z), (w, h, d), split = placement
                W, H = split.width, split.height
                scores.append(((min(W - w, H - h), i, j, k), [i, j, k]))
        
#     print(scores)
    indices = sorted(range(len(scores)), key=lambda i: scores[i][0])
    return scores[indices[0]][1]

def best_area_fit(actions):
    scores = []
    for i, item in enumerate(actions):
        for j, bin_ in enumerate(item):
            for k, placement in enumerate(bin_):
                item, (x, y, z), (w, h, d), split = placement
                W, H = split.width, split.height
                scores.append(((split.volume, min(W - w, H - h), i, j, k), [i, j, k]))
        
#     print(scores)
    indices = sorted(range(len(scores)), key=lambda i: scores[i][0])
    return scores[indices[0]][1]

def best_long_side_fit(actions):
    scores = []
    for i, item in enumerate(actions):
        for j, bin_ in enumerate(item):
            for k, placement in enumerate(bin_):
                item, (x, y, z), (w, h, d), split = placement
                W, H = split.width, split.height
                scores.append(((max(W - w, H - h), i, j, k), [i, j, k]))
        
    indices = sorted(range(len(scores)), key=lambda i: scores[i][0])
    return scores[indices[0]][1]