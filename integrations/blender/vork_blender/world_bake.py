# SPDX-License-Identifier: GPL-3.0-or-later
"""Snapshot a directional World through Cycles into a scene-linear lat-long map.

This is a bridge bake, never a fallback to an unrelated Background node. Window
coordinates require the evaluated perspective camera and an explicit approximation.
"""
import math


def validate(socket, seen=None, *, windows=None):
    from .world import UnsupportedWorld
    seen = set() if seen is None else seen
    if not socket.is_linked: return
    link = socket.links[0]; node = link.from_node
    key = link.from_socket.as_pointer()
    if key in seen: return
    seen.add(key)
    allowed = {'OUTPUT_WORLD', 'BACKGROUND', 'MIX_SHADER', 'ADD_SHADER', 'TEX_SKY',
               'TEX_ENVIRONMENT', 'TEX_IMAGE', 'MAPPING', 'TEX_COORD', 'RGB', 'VALUE',
               'HUE_SAT', 'SEPARATE_COLOR', 'COMBINE_COLOR', 'TEX_GRADIENT', 'TEX_NOISE',
               'GAMMA', 'BRIGHTCONTRAST', 'BLACKBODY', 'MATH', 'MAP_RANGE', 'MIX', 'MIX_RGB', 'VALTORGB', 'CURVE_RGB', 'REROUTE'}
    if node.type not in allowed:
        raise UnsupportedWorld(f'World {node.name!r}.{link.from_socket.name}: {node.type} cannot be baked as a directional environment')
    if node.type == 'TEX_COORD':
        if link.from_socket.name == 'Window' and windows is not None:
            windows.append(link.from_socket)
            return
        if link.from_socket.name not in ('Generated', 'Normal', 'Object') or node.object is not None:
            raise UnsupportedWorld(f'World {node.name!r}.{link.from_socket.name}: observer-dependent coordinates cannot be baked as a directional environment')
    if node.type == 'TEX_IMAGE' and node.image is None:
        raise UnsupportedWorld(f'World {node.name!r}: missing image')
    for inp in node.inputs:
        if inp.enabled: validate(inp, seen, windows=windows)


def window_projection(scene):
    """Return the pinhole frame slopes and world axes, including lens shift."""
    from .world import UnsupportedWorld
    camera = scene.camera if scene else None
    if not camera or camera.data.type != 'PERSP':
        raise UnsupportedWorld('World Window coordinates need a perspective camera')
    from .camera import film_corners
    corners = film_corners(scene)
    rotation = camera.matrix_world.to_quaternion().to_matrix()
    axes = [list(rotation.col[0]), list(rotation.col[1]), list(-rotation.col[2])]
    bounds = []
    for i in range(2):
        slopes = [-p[i]/p.z for p in corners]
        bounds.append((min(slopes), max(slopes)-min(slopes)))
    return axes, bounds


def project_window(tree, sockets, projection):
    """Project panorama directions into the film, extending border values."""
    new, link = tree.nodes.new, tree.links.new
    axes, bounds = projection
    ray = new('ShaderNodeTexCoord').outputs['Generated']

    def dot(axis):
        node = new('ShaderNodeVectorMath')
        node.operation = 'DOT_PRODUCT'
        link(ray, node.inputs[0])
        node.inputs[1].default_value = axis
        return node.outputs['Value']

    depth = new('ShaderNodeMath')
    depth.operation = 'MAXIMUM'
    link(dot(axes[2]), depth.inputs[0])
    depth.inputs[1].default_value = 1e-6
    window = new('ShaderNodeCombineXYZ')
    for i, (low, span) in enumerate(bounds):
        slope = new('ShaderNodeMath')
        slope.operation = 'DIVIDE'
        link(dot(axes[i]), slope.inputs[0])
        link(depth.outputs[0], slope.inputs[1])
        value = new('ShaderNodeMath')
        value.operation = 'MULTIPLY_ADD'
        value.use_clamp = True
        link(slope.outputs[0], value.inputs[0])
        value.inputs[1].default_value = 1/span
        value.inputs[2].default_value = -low/span
        link(value.outputs[0], window.inputs[i])
    for socket in sockets:
        for edge in list(socket.links):
            link(window.outputs[0], edge.to_socket)


def bake(world, directory, *, width=2048, filename='world-baked.exr', device=None, materials=None, projection=None, target='CYCLES'):
    """Render only World radiance; source scene, World and render settings stay intact."""
    import bpy
    from pathlib import Path
    from .world import UnsupportedWorld, WorldImport, medium
    output = world.node_tree.get_output_node(target)
    if output is None: raise UnsupportedWorld('World: no active output for the source engine')
    validate(output.inputs['Surface'], windows=[] if projection else None)
    if materials is None:
        materials = medium(output.inputs['Volume'])
    scene = bpy.data.scenes.new('vork directional World bake')
    copied_world = world.copy()
    camera_data = bpy.data.cameras.new('vork World bake camera')
    camera = bpy.data.objects.new('vork World bake camera', camera_data)
    try:
        scene.collection.objects.link(camera); scene.camera = camera
        scene.world = copied_world
        copied_output = copied_world.node_tree.get_output_node(target)
        if target == 'EEVEE':
            for other in list(copied_world.node_tree.nodes):
                if other.type == 'OUTPUT_WORLD' and other != copied_output:
                    copied_world.node_tree.nodes.remove(other)
            copied_output.target = 'ALL'
            copied_output.is_active_output = True
        if projection:
            windows = []
            validate(copied_output.inputs['Surface'], windows=windows)
            project_window(copied_world.node_tree, windows, projection)
        for link in list(copied_output.inputs['Volume'].links): copied_world.node_tree.links.remove(link)
        camera_data.type = 'PANO'; camera_data.panorama_type = 'EQUIRECTANGULAR'
        # Preserve the source environment texture's lat-long orientation. The
        # directional RGB oracle checks this Z-up to Y-up boundary end to end.
        camera.rotation_euler = (math.pi/2, 0, -math.pi/2)
        scene.render.engine = 'CYCLES'
        source = bpy.context.scene
        scene.cycles.device = device or source.cycles.device
        scene.cycles.samples = 1; scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = False
        scene.render.resolution_x = width; scene.render.resolution_y = width//2
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.render.filter_size = .01
        scene.render.use_compositing = False; scene.render.use_sequencer = False
        scene.render.image_settings.file_format = 'OPEN_EXR'
        scene.render.image_settings.color_depth = '32'
        path = Path(directory).resolve()/filename
        scene.render.filepath = str(path)
        scene.frame_set(source.frame_current, subframe=source.frame_subframe)
        result = bpy.ops.render.render(scene=scene.name, write_still=True)
        if 'FINISHED' not in result or not path.is_file():
            raise UnsupportedWorld(f'World radiance bake did not write {filename}')
    finally:
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(camera_data)
        bpy.data.scenes.remove(scene)
        bpy.data.worlds.remove(copied_world)
    node = dict(type='light', name='environment', shape='environment', color=[1,1,1], energy=1,
                material={'program':'std/environment_image', 'inputs':{'image':{'image':{'file':filename,'color_space':'Linear Rec.709'}}}})
    if materials: node['medium'] = 'world_medium'
    return WorldImport(None, node, 'environment', materials)


_direction_cache = {}


def isolated(world, directory, frame, subframe, cancelled=lambda: False, *, scene=None, on_window=None, target='CYCLES', materials=None, viewport=None, previous_view=None):
    """Blender prohibits a nested render inside a RenderEngine callback."""
    import bpy
    import json
    import subprocess
    from .bridge import run_helper
    from pathlib import Path
    from .world import UnsupportedWorld, WorldImport
    output = world.node_tree.get_output_node(target)
    windows = []
    validate(output.inputs['Surface'], windows=windows if on_window else None)
    projection = window_projection(scene) if windows else None
    if projection:
        on_window()

    def restore(description):
        from .world import medium
        result = WorldImport(**json.loads(description))
        # Live snapshots have unique directories and no document base path.
        # The snapshot owns the EXR until the session releases the document.
        if viewport:
            result.environment['material']['inputs']['image']['image']['file'] = str(image)
        result.materials = materials if materials is not None else medium(output.inputs['Volume'], print, cancelled)
        if result.materials:
            result.environment['medium'] = 'world_medium'
        return result

    source = directory/'direction.blend'
    # The serialized World covers values, links and node settings. Animation
    # and external pixels can change without changing those bytes.
    static = (not projection and not world.original.animation_data and not world.original.node_tree.animation_data
              and not any(n.type in {'TEX_IMAGE', 'TEX_ENVIRONMENT', 'GROUP'}
                          for n in world.node_tree.nodes))
    image = directory/'world-baked.exr'
    # Live snapshots have distinct directories. Retain the original owner
    # across unrelated edits, leaving in-flight images immutable.
    key = target, world.original.session_uid
    if viewport and static and previous_view and previous_view.direction:
        old_key, owner, description = previous_view.direction
        if key == old_key:
            image = Path(owner.name)/image.name
            viewport.direction = previous_view.direction
            return restore(description)
    bpy.data.libraries.write(str(source), {world.original}, path_remap='ABSOLUTE')
    previous = _direction_cache.pop(directory, None)
    if static and not viewport:
        import hashlib
        fingerprint = target, hashlib.sha256(source.read_bytes()).digest()
        if previous and previous[0] == fingerprint and image.is_file():
            stat = image.stat()
            if previous[1] == (stat.st_ino, stat.st_ctime_ns, stat.st_size):
                _direction_cache[directory] = previous
                return restore(previous[2])
    cmd = [bpy.app.binary_path, '--background', '--factory-startup', '--disable-autoexec',
           '--threads', '4', '--python-exit-code', '1', '-P', str(Path(__file__).resolve()),
           '--', str(source), world.name, str(frame), str(subframe), json.dumps(projection), target]
    with (directory/'direction.log').open('w') as log:
        status = run_helper(cmd, cancelled, stdout=log, stderr=subprocess.STDOUT)
    if status:
        raise UnsupportedWorld('Directional World bake failed, see direction.log')
    description = (directory/'direction.json').read_text()
    if static and viewport:
        viewport.direction = key, viewport.directory, description
    elif static:
        stat = image.stat()
        _direction_cache[directory] = fingerprint, (stat.st_ino, stat.st_ctime_ns, stat.st_size), description
    return restore(description)


if __name__ == '__main__':
    import bpy
    import json
    from pathlib import Path
    import sys
    from importlib import import_module
    package = Path(__file__).resolve().parent
    sys.path.insert(0, str(package.parent))
    bake = import_module(package.name + '.world_bake').bake
    file, name, frame, subframe, projection, target = sys.argv[-6:]
    with bpy.data.libraries.load(file) as (_, data):
        data.worlds = [name]
    bpy.context.scene.world = data.worlds[0]
    bpy.context.scene.frame_set(int(frame), subframe=float(subframe))
    # Bake only the surface. Reattach the evaluated atmosphere in the parent,
    # which already has any measured density samples cached.
    result = bake(data.worlds[0], Path(file).parent, device='CPU', materials={}, projection=json.loads(projection), target=target)
    Path(file).with_suffix('.json').write_text(json.dumps(vars(result)))
