# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport transport independent of Blender and its drawing thread."""
from functools import lru_cache
import mmap
import os
import secrets
import weakref


class Slot:
    def __init__(self, capacity):
        self.name = 'vork_' + secrets.token_hex(10)
        self.capacity = capacity
        if os.name == 'nt':
            self.mapping = mmap.mmap(-1, capacity, tagname=self.name)
        else:
            import _posixshmem
            name = '/'+self.name
            fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600)
            weakref.finalize(self, _posixshmem.shm_unlink, name)
            try:
                os.ftruncate(fd, capacity)
                if hasattr(os, 'posix_fallocate'):
                    os.posix_fallocate(fd, 0, capacity)
                self.mapping = mmap.mmap(fd, capacity)
            finally:
                os.close(fd)

    def descriptor(self):
        return dict(name=self.name, capacity=self.capacity)


def replacements(before, after, path=''):
    """Emit RFC 6901 pointers. A structure change replaces its containing collection."""
    if before is after:
        return
    if isinstance(before, dict) and isinstance(after, dict) and before.keys() == after.keys():
        for key, value in after.items():
            token = key.replace('~', '~0').replace('/', '~1')
            yield from replacements(before[key], value, path+'/'+token)
    elif isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        for index, value in enumerate(after):
            yield from replacements(before[index], value, path+'/'+str(index))
    elif type(before) is not type(after) or before != after:
        yield path, after


@lru_cache(maxsize=8)
def processor(config_file, device, view, look, exposure, gamma):
    import PyOpenColorIO as ocio
    config = ocio.Config.CreateFromFile(config_file)
    scene = config.getColorSpace('scene_linear').getName()
    group = ocio.GroupTransform()
    gain = 2.0**exposure
    group.appendTransform(ocio.MatrixTransform(matrix=[gain,0,0,0, 0,gain,0,0, 0,0,gain,0, 0,0,0,1]))
    if look != 'None':
        group.appendTransform(ocio.LookTransform(src=scene, dst=scene, looks=look))
    group.appendTransform(ocio.DisplayViewTransform(src=scene, display=device, view=view))
    if gamma != 1:
        group.appendTransform(ocio.ExponentTransform(value=[1/max(gamma, .001)]*3+[1]))
    return config.getProcessor(group).getDefaultCPUProcessor()


def display(data, settings):
    import numpy as np
    values = np.frombuffer(data, dtype='<f4').copy().reshape((-1, 4))
    alpha = values[:, 3:4]
    np.divide(values[:, :3], alpha, out=values[:, :3], where=alpha > 0)
    processor(*settings).applyRGBA(values)
    return values.ravel()


def filter_motion(pixels, width, height):
    """Compact separable tent in display space, with coverage-weighted colour."""
    import numpy as np
    values = np.clip(pixels.reshape(height, width, 4), 0, 1)
    values[:, :, :3] *= values[:, :, 3:]
    for axis in (0, 1):
        rows = values.swapaxes(axis, 0)
        padded = np.pad(rows, ((1, 1), (0, 0), (0, 0)), mode='edge')
        rows[:] = (padded[:-2] + padded[2:] + padded[1:-1]*2) * .25
    alpha = values[:, :, 3:]
    np.divide(values[:, :, :3], alpha, out=values[:, :, :3], where=alpha > 0)
    return values.ravel()
