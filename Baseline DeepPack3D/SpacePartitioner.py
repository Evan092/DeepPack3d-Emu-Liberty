import numpy as np
import matplotlib.pyplot as plt

from geometry import Cuboid

class Renderer:
    def __init__(self):
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(projection='3d')
        plt.close()
        
    def clear(self):
        self.ax.clear()
        
    def draw(self, box, color=None, mode='fill'):
        if color is None:
            color = (*np.random.random((3,)) * 0.7 + 0.3, 0.6)
            
        ax = self.ax
        x, y, z = box.left, box.back, box.bottom
        dx, dy, dz = box.width, box.depth, box.height
        if mode == 'fill':
            xx = np.linspace(x, x + dx, 2)
            yy = np.linspace(y, y + dy, 2)
            zz = np.linspace(z, z + dz, 2)

            xx, yy = np.meshgrid(xx, yy)

            l1, l2 = xx.shape
            z0 = np.ones([l1, l2]) * z
            ax.plot_surface(xx, yy, z0, color=color)
            ax.plot_surface(xx, yy, z0 + dz, color=color)

            yy, zz = np.meshgrid(yy, zz)
            ax.plot_surface(x, yy, zz, color=color)
            ax.plot_surface(x + dx, yy, zz, color=color)

            xx, zz = np.meshgrid(xx, zz)
            ax.plot_surface(xx, y, zz, color=color)
            ax.plot_surface(xx, y + dy, zz, color=color)
        elif mode == 'stroke':
            xx = [x, x, x + dx, x + dx, x]
            yy = [y, y + dy, y + dy, y, y]
            kwargs = {'alpha': 1, 'color': color}
            ax.plot3D(xx, yy, [z] * 5, **kwargs)
            ax.plot3D(xx, yy, [z + dz] * 5, **kwargs)
            ax.plot3D([x, x], [y, y], [z, z + dz], **kwargs)
            ax.plot3D([x, x], [y + dy, y + dy], [z, z + dz], **kwargs)
            ax.plot3D([x + dx, x + dx], [y + dy, y + dy], [z, z + dz], **kwargs)
            ax.plot3D([x + dx, x + dx], [y, y], [z, z + dz], **kwargs)
            
        return color
    
    def show(self):
        return (self.fig)
        
def render(size, spaces, colors):
    r = Renderer()

    for box in spaces:
        colors[box] = r.draw(box, color=colors[box] if box in colors else None)

    r.draw(Cuboid(0, 0, 0, *size), color='red', mode='stroke')
    return r.show()
    
class SpacePartitioner:
    def __init__(self, size, floor_height=0, v_pad_headroom=0, h_pad_headroom=0):
        self.size = size
        self.floor_height = floor_height
        w, h, d = size
        # Horizontal headroom lets a box's clearance hang past the pallet edge so boxes can sit flush with it
        self.internal_size = (w + h_pad_headroom, h + v_pad_headroom, d + h_pad_headroom)
        self.reset()
        self._colors = {}
        
    def reset(self):
        w, h, d = self.internal_size
        self.free_splits = [Cuboid(0, 0, 0, w, h, d)]
        self.splits = []
        self.actual_splits = []
        actual_width, _, actual_depth = self.size
        self.height_map = np.full(
            (actual_depth, actual_width), self.floor_height, dtype=float)
        self.actual_height_map = np.zeros(
            (actual_depth, actual_width), dtype=float)
        
    def fit(self, cuboid):
        outer = Cuboid(0, 0, 0, *self.internal_size)
        
        if not outer.contain(cuboid):
            return False
        
        # print(len(self.splits), len(self.free_splits))
        if len(self.splits) < len(self.free_splits):
            for split in self.splits:
                if split.intersect(cuboid):
                    return False
            return True
        
        for split in self.free_splits:
            if split.contain(cuboid):
                return True
        return False
    
    def add(self, cuboid, actual_cuboid=None):
        if not self.fit(cuboid):
            return False

        if actual_cuboid is None:
            actual_cuboid = cuboid
            
        self.splits.append(cuboid)
        self.actual_splits.append(actual_cuboid)
        
        (_, _, _), (_, top, _) = cuboid.bounding_box()
        width, _, depth = self.size

        (actual_left, _, actual_back), (actual_right, actual_top, actual_front) = actual_cuboid.bounding_box()
        actual_left, actual_back = int(actual_left), int(actual_back)
        actual_right = int(min(actual_right, width))
        actual_front = int(min(actual_front, depth))
        actual_base = np.max(
            self.actual_height_map[actual_back:actual_front, actual_left:actual_right])
        # Only the cells under the item get its padded top. Raising its clearance margin too would let a
        # neighbour's footprint "rest" on that empty margin; the padded splits already keep the gap clear.
        self.height_map[actual_back:actual_front, actual_left:actual_right] = np.maximum(
            self.height_map[actual_back:actual_front, actual_left:actual_right], top)
        item_height = actual_top - actual_cuboid.bottom
        self.actual_height_map[
            actual_back:actual_front, actual_left:actual_right
        ] = actual_base + item_height
        
        partitions = []
        new_partitions = []
        for partition in self.free_splits:
            if partition.intersect(cuboid):
                new_partitions.extend(partition.split(cuboid))
            else:
                partitions.append(partition)
                
        n_partitions = len(partitions)
        # only overlapped partitions create smaller partitions
        # no need to check new_partition.contain(non_overlapped)
        for i in range(len(new_partitions)):
            contained = False
            
            partition = new_partitions[i]
            
            # possible to have contained partitions in new partitions
            for j in range(len(new_partitions)):
                # impossible to have two identical partitions
                # no need to check both a.contain(b) and b.contain(a)
                if i != j and new_partitions[j].contain(partition):
                    contained = True
                    break
                    
            if not contained:
                for j in range(n_partitions):
                    if partitions[j].contain(partition):
                        contained = True
                        break
            
            # preserve order
            if not contained:
                partitions.append(partition)
                
        self.free_splits = partitions
        
        return True
    
    def space_utilization(self):
        used = np.sum([split.volume for split in self.actual_splits])
        return used / np.prod(self.size)
        
    def render(self, free=False):
        if free:
            splits = self.free_splits
        else:
            splits = self.actual_splits
        return render(self.size, splits, self._colors)
    