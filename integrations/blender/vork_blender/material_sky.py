# SPDX-License-Identifier: GPL-3.0-or-later
"""Render analytic material skies outside the F12 callback."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import bpy


def lookup(path, settings, cancelled):
    from .bridge import run_helper
    # Each slot keeps one map. Invalidate on a settings or Blender build change.
    params = json.dumps(settings, allow_nan=False)
    stamp = path.with_suffix('.json')
    identity = repr(bpy.app.build_hash) + params
    if path.is_file() and stamp.is_file() and stamp.read_text() == identity:
        return
    with TemporaryDirectory(dir=path.parent) as directory:
        target = Path(directory) / path.name
        cmd = [bpy.app.binary_path, '--background', '--factory-startup', '--disable-autoexec',
               '--threads', '4', '--python-exit-code', '1', '-P', str(Path(__file__).resolve()),
               '--', str(target), params]
        log = path.with_suffix('.log')
        with log.open('w') as stream:
            if run_helper(cmd, cancelled, stdout=stream, stderr=subprocess.STDOUT):
                raise RuntimeError(f'Blender sky bake failed, see {log.name}')
        stamp.unlink(missing_ok=True)
        target.replace(path)
        stamp.write_text(identity)


if __name__ == '__main__':
    from importlib import import_module
    package = Path(__file__).resolve().parent
    sys.path.insert(0, str(package.parent))
    bake = import_module(package.name + '.world_bake').bake
    path = Path(sys.argv[-2])
    world = bpy.data.worlds.new('Sky lookup')
    world.use_nodes = True
    tree = world.node_tree
    sky = tree.nodes.new('ShaderNodeTexSky')
    sky.sky_type, sky.sun_direction, sky.turbidity, sky.ground_albedo = json.loads(sys.argv[-1])
    tree.links.new(sky.outputs['Color'], tree.nodes.get('Background').inputs['Color'])
    bake(world, path.parent, filename=path.name, device='CPU')
