import numpy as np
from conveyor import *
from SpacePartitioner import *
from geometry import *
from binpacker import *
import math

class Env:
    def __init__(self, verbose):
        self.verbose = verbose
        self._state = None
        
    def reset(self):
        raise Exception('not implemented')
        
    def state(self, step=False):
        raise Exception('not implemented')
        
    def step(self, action):
        raise Exception('not implemented')
        
    def actions(self):
        raise Exception('not implemented')
        
def indices(actions):
    return [
        (i, j, k) 
        for i in range(len(actions)) 
        for j in range(len(actions[i])) 
        for k in range(len(actions[i][j]))
    ]

class MultiBinPackerEnv(Env):
    def __init__(self, n_bins, size, k=1, max_bins=None, max_items=None, replace='all', verbose=False, prealloc_bins=0, prealloc_items=0, shuffle=False, use_rotate=True, use_skip=True, h_pad=1, v_pad=0.5, min_support=0.5, expanded_candidates=False):
        super().__init__(verbose)
        self.n_bins = n_bins
        self.size = size
        self.k = k

        self.h_pad = h_pad
        self.v_pad = v_pad
        # Minimum fraction of a box's footprint that must rest at its physical support height
        self.min_support = min_support
        self.inv_scale = 1.0

        _, height, _ = size
        self.v_pad_headroom = (height + 1) * v_pad
        
        self.packers = [
            SpacePartitioner(
                size,
                floor_height=v_pad,
                v_pad_headroom=self.v_pad_headroom,
                h_pad_headroom=h_pad,
            )
            for _ in range(n_bins)
        ]
        self.conveyor = Conveyor(k, 
                                 max_items=max_items, 
                                 prealloc_bins=prealloc_bins, 
                                 prealloc_items=prealloc_items, 
                                 shuffle=shuffle
                                )
        
        self.max_bins = -1 if max_bins is None else max_bins
        self.used_bins = n_bins
        
        self.used_packers = [] + self.packers
        self.replace = replace # {'max', 'min', 'all'}
        
        self.use_rotate = use_rotate
        self.use_skip = use_skip
        self.expanded_candidates = expanded_candidates
        
    def reset(self):
        for packer in self.packers:
            packer.reset()
        self.conveyor.reset()
        
        self._state = None
        self.used_bins = self.n_bins
        self.used_packers = []
        return self.state()
    
    def state(self, step=False):
        if step or self._state is None:
            items = list(self.conveyor.peek())
            h_maps = np.array(self._height_maps())
#             print(items)
#             print(self.actions(items, h_maps, rotate=True, skip=True))
            actions = list(self.actions(items, h_maps, rotate=self.use_rotate, skip=self.use_skip))
    
            self._state = (items, h_maps, actions)
        
        return self._state
    
    def _height_maps(self):
        return [packer.height_map.copy() for packer in self.packers]

    def release_height(self, j, x, z, w, d):
        """Height to release a box from for physics: one v_pad above where it will physically rest."""
        footprint = self.packers[j].actual_height_map[int(z):int(z + d), int(x):int(x + w)]
        return float(np.max(footprint)) + self.v_pad
    
    def placeable_coords(self, packer, h_map, size):
        width, height, depth = size
        padded_size = (
            width + self.h_pad,
            height + self.v_pad,
            depth + self.h_pad,
        )

        splits = {}
        for split in packer.free_splits:
            if (split.top < self.size[1]) or (not split.fit(padded_size)):
                continue
            split_x, _, split_z = split.coord
            # Near corners round up and far corners round down so snapping never pushes a box out of its split
            near_x, near_z = math.ceil(split_x), math.ceil(split_z)
            if self.expanded_candidates:
                far_x = math.floor(split.right - padded_size[0])
                far_z = math.floor(split.front - padded_size[2])
                candidates = (
                    (near_x, near_z),
                    (far_x, near_z),
                    (near_x, far_z),
                    (far_x, far_z),
                )
            else:
                candidates = ((near_x, near_z),)

            for x, z in candidates:
                if x < 0 or z < 0:
                    continue
                # Only the physical box must be on the pallet; its clearance may hang past the edge
                if x + width > self.size[0] or z + depth > self.size[2]:
                    continue
                splits.setdefault((x, z), split)

        if self.expanded_candidates:
            for placed in packer.actual_splits:
                for x in (int(placed.x), int(placed.right)):
                    for z in (int(placed.z), int(placed.front)):
                        if x + width <= self.size[0] and z + depth <= self.size[2]:
                            splits.setdefault((x, z), None)
        
        xyz = []
        for (x, z), split in splits.items():
            actual_placement = packer.actual_height_map[
                z:z + depth, x:x + width]
            actual_y = np.amax(actual_placement)
            if actual_y + height > self.size[1]:
                continue

            # Padded heights drift 0.5 per layer, so they can't be used to judge support
            if np.count_nonzero(actual_placement == actual_y) / (width * depth) < self.min_support:
                continue

            placement = h_map[z:z + depth, x:x + width]
            y = np.amax(placement)
            padded_cuboid = Cuboid(x, y, z, *padded_size)
            if not packer.fit(padded_cuboid):
                continue

            if split is None:
                split = next(
                    (free_split for free_split in packer.free_splits
                     if free_split.contain(padded_cuboid)),
                    None,
                )
            if split is not None:
                xyz.append((x, y, z, split))
        
        return xyz
    
    def actions(self, items, h_maps, rotate, skip):
        actions = []
        
        for item in items:
            if item is None:
                continue
            
            bin_actions = []
            for i, packer in enumerate(self.packers):
                item_actions = []
#                 print(items)
                for size in rotated_sizes(item, rotate):
                    for x, y, z, split in self.placeable_coords(packer, h_maps[i], size):
                        item_actions.append((i, (x, y, z), size, split))
                bin_actions.append(item_actions)
            actions.append(bin_actions)
                
            # always pick the first available item
            if not skip:
                return actions
            
        return actions
    
    def step(self, action):
        items, h_maps, actions = self.state()
        
        # item, bin, rotation_placement
        i, j, k = action
        _, (x, y, z), (w, h, d), _ = actions[i][j][k]
        
        packer = self.packers[j]
        actual_cuboid = Cuboid(x, y, z, w, h, d)
        padded_cuboid = Cuboid(
            x, y, z,
            w + self.h_pad,
            h + self.v_pad,
            d + self.h_pad,
        )
        if not packer.add(padded_cuboid, actual_cuboid=actual_cuboid):
            raise Exception(f'invalid space {actual_cuboid}')
        self.conveyor.grab(i)
        
#         if self.verbose:
#             print(f'action: {action}, item: {i}, bin: {j}, rotated item: {(w, h, d)}, coord: {(x, y, z)}')
#             sns.heatmap(self.p_map(cuboid), vmin=0.0, vmax=1.0, cmap='coolwarm')
#             plt.show()
        
        next_state = self.state(step=True)
        
        # reward shaping
        items, h_maps, actions = next_state
        
        item = items[i]
        h_map = packer.actual_height_map
        
        volume = np.sum([split.volume for split in packer.actual_splits])
        pyramid = volume / np.sum(h_map)
        compactness = volume / np.prod((packer.size[0], np.amax(h_map), packer.size[2]))
        reward = (pyramid + compactness) / 2
        
        done = len(indices(actions)) == 0
        
        if done:
            if self.max_bins != -1 and self.used_bins + 1 > self.max_bins:
                for i, packer in enumerate(packer for packer in self.packers if packer.space_utilization() != 0):
                    self.used_packers.append(packer)
                    loc = self.packers.index(packer)
                    if self.verbose:
                        print(f'bin {self.used_bins - self.n_bins + i}, loc: {loc}, space util: {packer.space_utilization() * 100:.2f}, packed items: {len(packer.splits)}')
                done = True
            else:
                if self.replace == 'max':
                    loc = np.argmax([packer.space_utilization() for packer in self.packers])
                    packer = self.packers[loc]
                    if self.verbose:
                        print(f'bin {self.used_bins - self.n_bins}, loc: {loc}, space util: {packer.space_utilization() * 100:.2f}, packed items: {len(packer.splits)}')

                    self.used_packers.append(self.packers[loc])
                    self.packers[loc] = SpacePartitioner(
                        self.size,
                        floor_height=self.v_pad,
                        v_pad_headroom=self.v_pad_headroom,
                        h_pad_headroom=self.h_pad,
                    )
                    self.packers[loc].reset()
                    added = 1
                    self.used_bins += 1
                elif self.replace == 'all':
                    added = 0
                    while True:
                        loc = np.argmax([packer.space_utilization() for packer in self.packers])
                        packer = self.packers[loc]
                        
                        if packer.space_utilization() == 0:
                            break
                        if self.max_bins != -1 and self.used_bins + 1 > self.max_bins:
                            break
                        if self.verbose:
                            print(f'bin {self.used_bins - self.n_bins}, loc: {loc}, space util: {packer.space_utilization() * 100:.2f}, packed items: {len(packer.splits)}')

                        self.used_packers.append(self.packers[loc])
                        self.packers[loc] = SpacePartitioner(
                            self.size,
                            floor_height=self.v_pad,
                            v_pad_headroom=self.v_pad_headroom,
                            h_pad_headroom=self.h_pad,
                        )
                        self.packers[loc].reset()
                        added += 1
                        self.used_bins += 1
                else:
                    raise Exception('not implemented')
                
                next_state = self.state(step=True)
                items, h_maps, actions = next_state
                done = len(indices(actions)) == 0
                if done:
                    for i, packer in enumerate(packer for packer in self.packers if packer.space_utilization() != 0):
                        self.used_packers.append(packer)
                        loc = self.packers.index(packer)
                        if self.verbose:
                            print(f'bin {self.used_bins - self.n_bins + i + 1}, loc: {loc}, space util: {packer.space_utilization() * 100:.2f}, packed items: {len(packer.splits)}')
                    self.used_bins -= len([packer for packer in self.packers if packer.space_utilization() == 0])
#                 if not done:
#                     self.used_bins += added
#                     pass
            if self.verbose: print()
                
        return next_state, reward, done
    
    def p_map(self, i_bin, cuboid):
        x, y, z, w, h, d = cuboid
        
        W, H, D = self.packers[i_bin].size
        mask = np.zeros((D, W))
        mask[z:z + d, x:x + w] = h / H
        
        return mask
    
    def i_map(self, i_bin, items):
        W, H, D = self.packers[i_bin].size
        
        masks = np.zeros((self.k, 3))
        for i, item in enumerate(items):
            if item is None:
                continue
            w, h, d = item
            masks[i] = (w / W, h / H, d / D)

        return masks
    
