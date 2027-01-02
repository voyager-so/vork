# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate supported Blender World graphs to vork's environment-light contract.

Run inside Blender. Only nodes reachable from the active Cycles World output
participate. Unsupported links raise a named error instead of selecting unrelated
Background or Environment Texture nodes elsewhere in the tree.
"""
from dataclasses import dataclass
import math

from mathutils import Euler, Matrix
from .pose import basis_matrix
from .sockets import active_link, muted_input, ShaderMix
from .light_graph import Evaluator, UnsupportedLight, finite_f32


class UnsupportedWorld(ValueError):
    pass


class UnsupportedWorldVolume(UnsupportedWorld):
    """A volume cannot be replaced by fallback World illumination."""


def unsupported(node, socket, reason):
    raise UnsupportedWorld(f'World {node.name!r}.{socket}: {reason}')


def constant(node, name, evaluator=None):
    socket = node.inputs[name]
    if active_link(socket) is None:
        return socket.default_value
    if socket.type != 'VALUE':
        unsupported(node, name, 'linked parameters are not translated')
    try:
        return (evaluator or Evaluator()).value(socket)
    except UnsupportedLight as error:
        unsupported(node, name, str(error))


def mapping(socket):
    link = active_link(socket)
    if link is None:
        return Matrix.Identity(3)
    node = link.from_node
    if node.mute:
        unsupported(node, link.from_socket.name, 'muted-node bypass is not translated')
    if node.type == 'TEX_COORD' and link.from_socket.name == 'Generated':
        return Matrix.Identity(3)
    if node.type != 'MAPPING':
        unsupported(node, link.from_socket.name, 'expected a World direction or Mapping node')
    location = constant(node, 'Location') if node.inputs.get('Location') else (0., 0., 0.)
    scale = constant(node, 'Scale')
    # A positive uniform scale cancels when a direction is normalized. Other
    # affine maps need directional resampling, not a light rotation.
    if any(v != 0 for v in location):
        unsupported(node, 'Location', 'translated directions require angular resampling')
    if not (scale[0] == scale[1] == scale[2] and scale[0] > 0):
        unsupported(node, 'Scale', 'nonuniform or nonpositive direction scale requires angular resampling')
    rotation = Euler(tuple(constant(node, 'Rotation')), 'XYZ').to_matrix()
    if node.vector_type == 'TEXTURE':
        rotation.transpose()
    return rotation @ mapping(node.inputs['Vector'])


@dataclass
class Radiance:
    image: object
    color: tuple
    rotation: object


def color(socket, camera, evaluator=None):
    link = active_link(socket)
    if link is None:
        return Radiance(None, tuple(socket.default_value[:3]), Matrix.Identity(3))
    node = link.from_node
    if node.type != 'TEX_ENVIRONMENT' or node.mute:
        try:
            rgb = (evaluator or Evaluator()).value(socket)
        except UnsupportedLight as error:
            # Environment images and camera-ray branches need spatial evaluation.
            if node.type not in ('MIX', 'MIX_RGB') or node.mute:
                unsupported(node, link.from_socket.name, str(error))
        else:
            return Radiance(None, tuple(rgb[:3]), Matrix.Identity(3))
    if node.type == 'TEX_ENVIRONMENT':
        if not node.image:
            unsupported(node, 'Color', 'missing environment image')
        if node.interpolation != 'Linear':
            unsupported(node, 'Color', 'only linear environment filtering is translated')
        if node.projection != 'EQUIRECTANGULAR':
            unsupported(node, 'Color', 'only equirectangular environment images are translated')
        if link.from_socket.name != 'Color':
            unsupported(node, link.from_socket.name, 'expected environment Color')
        return Radiance(node.image, (1., 1., 1.), mapping(node.inputs['Vector']))
    if node.type == 'MIX' and node.data_type == 'RGBA' and node.blend_type == 'MIX':
        # Blender's Mix node has several identically named inactive sockets.
        if node.clamp_result:
            unsupported(node, 'Result', 'clamped World colours require graph evaluation')
        factor = node.inputs[0]
        first, second = node.inputs[6], node.inputs[7]
    elif node.type == 'MIX_RGB' and node.blend_type == 'MIX':
        if node.use_clamp:
            unsupported(node, 'Color', 'clamped World colours require graph evaluation')
        factor, first, second = node.inputs[:3]
    else:
        unsupported(node, link.from_socket.name, f'{node.type} colour evaluation is not translated')
    factor_link = active_link(factor)
    if factor_link is not None:
        if factor_link.from_node.type != 'LIGHT_PATH' or factor_link.from_socket.name != 'Is Camera Ray':
            unsupported(node, 'Factor', 'only Is Camera Ray branching is translated')
        weight = float(camera)
    else:
        weight = float(factor.default_value)
    if weight == 0:
        return color(first, camera, evaluator)
    if weight == 1:
        return color(second, camera, evaluator)
    unsupported(node, 'Factor', 'mixed World radiance requires graph evaluation')


def background(socket, camera):
    # Scope memoization to this traversal. Camera and lighting branches can
    # select different values from the same Light Path socket.
    evaluator = Evaluator()
    try:
        return _background(socket, camera, evaluator)
    except UnsupportedLight as error:
        unsupported(socket.node, socket.name, str(error))


def _background(socket, camera, evaluator):
    link = active_link(socket)
    if link is None:
        return Radiance(None, (0., 0., 0.), Matrix.Identity(3))
    return evaluator.cached(('world', camera), link.from_socket, _radiance,
                            socket, link, camera, evaluator)


def _radiance(socket, link, camera, evaluator):
    node = link.from_node
    if link.from_socket.type != 'SHADER':
        if node.type == 'TEX_ENVIRONMENT':
            return color(socket, camera)
        try:
            rgb = evaluator.value(socket)
        except UnsupportedLight as error:
            unsupported(node, link.from_socket.name, str(error))
        return Radiance(None, tuple(rgb[:3]), Matrix.Identity(3))
    def visit(target):
        return _background(target, camera, evaluator)

    if node.mute:
        source = muted_input(link.from_socket)
        if source is None:
            unsupported(node, 'Surface', 'muted shader has no bypass')
        return visit(source)
    if node.type in ('GROUP', 'GROUP_INPUT'):
        return evaluator.group(node, link.from_socket, visit)
    if node.type == 'REROUTE':
        return visit(node.inputs[0])
    if node.type in ('ADD_SHADER', 'MIX_SHADER'):
        def factor_value(factor):
            edge = active_link(factor)
            if (edge and not edge.from_node.mute and edge.from_node.type == 'LIGHT_PATH'
                    and edge.from_socket.name == 'Is Camera Ray'):
                return float(camera)
            return evaluator.value(factor)

        terms = ShaderMix.read(node).weighted(factor_value)
        if len(terms) == 1:
            return visit(terms[0][1])
        (a, left), (b, right) = terms
        first, second = visit(left), visit(right)
        if first.image is None and second.image is None:
            return Radiance(None, tuple(a*x+b*y for x,y in zip(first.color, second.color)), Matrix.Identity(3))
        unsupported(node, 'Surface', 'mixed directional World radiance requires resampling')
    if node.type != 'BACKGROUND':
        unsupported(node, 'Surface', f'{node.type} shader evaluation is not translated')
    strength = constant(node, 'Strength', evaluator)
    result = color(node.inputs['Color'], camera, evaluator)
    scaled = tuple(v * strength for v in result.color)
    if not all(finite_f32(x) for x in scaled):
        unsupported(node, 'Strength', 'World radiance outside finite float32 range')
    return Radiance(result.image, scaled, result.rotation)


@dataclass
class WorldImport:
    image: object
    environment: dict
    background: object
    materials: dict
    camera_image: object = None


def medium(socket, on_estimate=None, cancelled=lambda: False, report=None):
    """Keep world fog independent of its surface illumination, including bakes."""
    from .volume import empty_volume, homogeneous
    if empty_volume(socket):
        return {}
    try:
        estimates = {} if on_estimate else None
        source, inputs = homogeneous(socket, approximate=estimates, cancelled=cancelled, report=report)
    except ValueError as error:
        raise UnsupportedWorldVolume(f'World {error}') from error
    if estimates:
        on_estimate(', '.join(f'{name} = {value:.5g}' for name, value in estimates.items()))
    return {'world_medium': {'program': {'source': source}, 'inputs': inputs}}


def translate(world, *, target='CYCLES', bake_directory=None, on_bake=None, on_volume_loss=None, on_estimate=None,
              cancelled=lambda: False, report=None, materials=None):
    """Return WorldImport with image, environment, background and materials.

    The caller writes image pixels as scene-linear HDR bound as `world` and
    merges materials into the scene. A constant camera background overrides only
    uncovered camera pixels while lighting and media keep the active World graph.
    """
    identity = Matrix.Identity(3)
    # A caller that may need an isolated directional bake keeps this
    # table so the bake can reuse the resolved atmosphere unchanged.
    if materials is None:
        materials = {}
    if world is None:
        lighting = camera = Radiance(None, (0., 0., 0.), identity)
    elif not world.use_nodes:
        lighting = camera = Radiance(None, tuple(world.color), identity)
    else:
        output = world.node_tree.get_output_node(target)
        if output is None:
            raise UnsupportedWorld(f'World: no active {target} output')
        try:
            materials.update(medium(output.inputs['Volume'], on_estimate, cancelled, report))
        except UnsupportedWorldVolume as error:
            if on_volume_loss is None:
                raise
            on_volume_loss(str(error))
        try:
            lighting = background(output.inputs['Surface'], False)
            camera = background(output.inputs['Surface'], True)
        except UnsupportedWorld:
            if bake_directory is None: raise
            from .world_bake import bake
            result = bake(world, bake_directory, materials=materials, target=target)
            if on_bake is not None:
                on_bake('Cycles directional World resampled at 2048x1024 into float32 scene-linear EXR; no source geometry or display transform')
            return result
    if not all(finite_f32(v) and v >= 0 for v in lighting.color + camera.color):
        raise UnsupportedWorld('World: radiance must be finite and nonnegative')
    node = dict(type='light', name='environment', shape='environment', color=list(lighting.color), energy=1)
    if materials:
        node['medium'] = 'world_medium'
    if camera.image is not None and lighting.image is None:
        # Keep the visible sky separate from constant illumination. The light
        # transform rotates only the image because the other branch is uniform.
        basis = basis_matrix(3)
        q = (basis @ camera.rotation.transposed() @ basis.transposed()).to_quaternion()
        source = '''import vork;
struct Inputs { Image sky; float3 tint; float3 lighting; };
float3 environment(EnvironmentContext ctx, Inputs i) {
    if(!ctx.camera) return i.lighting;
    float3 d = normalize(ctx.direction);
    float u = dot(d.xz,d.xz)>0 ? atan2(d.z,d.x)/6.283185307179586+0.5 : 0.5;
    float2 uv = float2(u,acos(clamp(d.y,-1.,1.))/3.141592653589793);
    return sample(i.sky,uv,ctx).rgb*i.tint;
}'''
        node.update(color=[1., 1., 1.], rotation=[q.x, q.y, q.z, q.w],
                    material=dict(program=dict(source=source), inputs=dict(
                        sky=dict(image='camera_sky'), tint=list(camera.color), lighting=list(lighting.color))))
        return WorldImport(None, node, 'environment', materials, camera.image)
    if lighting.image is not None:
        # Mapping transforms the lookup direction. A light transform acts in the
        # opposite direction, after converting Blender Z-up to vork Y-up.
        basis = basis_matrix(3)
        q = (basis @ lighting.rotation.transposed() @ basis.transposed()).to_quaternion()
        node.update(material={'program':'std/environment_image','inputs':{'image':{'image':'world'}}}, rotation=[q.x, q.y, q.z, q.w])
    if camera.image is None:
        camera_background = list(camera.color)
    elif (camera.image == lighting.image and camera.color == lighting.color
          and camera.rotation == lighting.rotation):
        camera_background = 'environment'
    else:
        raise UnsupportedWorld('World: distinct textured camera and lighting backgrounds need separate environments')
    return WorldImport(lighting.image, node, camera_background, materials)


def preprocess_image(environment, directory, threshold=10, angle=None):
    """Author the HDR split through std, before handing declarations to the kernel."""
    import json
    from . import runtime
    from pathlib import Path
    import subprocess
    directory = Path(directory).resolve()
    if threshold <= 0:
        return
    result = subprocess.run([str(runtime.locate()), 'std', 'environment', '-'],
                            input=json.dumps(dict(file=str(directory/'world.hdr'), output=str(directory/'world-lighting.exr'),
                                                  scene_dir=str(directory), name=environment['name'],
                                                  threshold=threshold, color_space='Linear Rec.709')),
                            text=True, capture_output=True, check=True, creationflags=runtime.FLAGS)
    fragment = json.loads(result.stdout)
    material = fragment['materials'][fragment['nodes'][0]['material']]
    for binding in material['inputs'].values():
        binding['image'] = dict(fragment['images'][binding['image']])
    environment['material'] = material
    for sun in fragment['nodes'][1:]:
        if angle is not None:
            sun['angle'] = angle
        sun['energy'] *= environment.get('energy', 1)
        sun['color'] = [v*t for v, t in zip(sun['color'], environment.get('color', [1, 1, 1]))]
        environment.setdefault('children', []).append(sun)
