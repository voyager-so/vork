# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure Blender noise outside the active render's dependency graph."""
from collections import OrderedDict
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import bpy
import numpy as np

COUNT = 65536
CONTROLS = ('Scale', 'Detail', 'Roughness', 'Lacunarity', 'Distortion')


_cache = OrderedDict()


def samples(values, output, cancelled):
    key = values, output
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    from .bridge import run_helper
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'samples.npy'
        command = [bpy.app.binary_path, '-b', '--factory-startup', '--disable-autoexec',
                   '--threads', '2', '--python-exit-code', '1', '-P', str(Path(__file__).resolve()),
                   '--', json.dumps(values), output, str(path)]
        try:
            if run_helper(command, cancelled, timeout=30, stdout=subprocess.DEVNULL):
                raise ValueError('Blender noise measurement failed')
            data = np.load(path, allow_pickle=False)
            _cache[key] = data
            if len(_cache) > 8:
                _cache.popitem(last=False)
            return data
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f'cannot measure noise: {exc}') from exc


def measure(values, output, path):
    ng = bpy.data.node_groups.new('Noise probe', 'GeometryNodeTree')
    for io in ('INPUT', 'OUTPUT'):
        ng.interface.new_socket(name='Geometry', in_out=io, socket_type='NodeSocketGeometry')
    new, link = ng.nodes.new, ng.links.new
    noise = new('ShaderNodeTexNoise')
    noise.noise_dimensions = '3D'
    noise.normalize = True
    noise.noise_type = 'FBM'
    for name, value in zip(CONTROLS, values, strict=True):
        noise.inputs[name].default_value = value
    link(new('GeometryNodeInputPosition').outputs[0], noise.inputs['Vector'])
    store = new('GeometryNodeStoreNamedAttribute')
    store.data_type = 'FLOAT_COLOR'
    store.inputs['Name'].default_value = 'probe'
    link(new('NodeGroupInput').outputs[0], store.inputs['Geometry'])
    link(noise.outputs[output], store.inputs['Value'])
    link(store.outputs[0], new('NodeGroupOutput').inputs[0])
    mesh = bpy.data.meshes.new('Probe')
    ob = bpy.data.objects.new('Probe', mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.modifiers.new('Measure', 'NODES').node_group = ng
    mesh.vertices.add(COUNT)
    points = np.random.default_rng(191).uniform(-100, 100, COUNT * 3)
    mesh.vertices.foreach_set('co', points.astype('f'))
    mesh.update()
    data = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    colors = np.empty(COUNT * 4, 'f')
    data.attributes['probe'].data.foreach_get('color', colors)
    np.save(path, colors.reshape(-1, 4)[:, :3])


if __name__ == '__main__':
    measure(json.loads(sys.argv[-3]), *sys.argv[-2:])
