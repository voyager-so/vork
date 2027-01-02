# SPDX-License-Identifier: GPL-3.0-or-later
"""Recognize surface graphs that the standard material can represent directly."""
import math

from .materials import (
    PRINCIPLED_INPUTS, PRINCIPLED_UNSUPPORTED, UnsupportedMaterial, active_link, image_color_operation,
    group_output, group_socket, metallic_endpoint, nonzero_input, principled_distribution_issue,
)


def linked_source(socket):
    link = active_link(socket) if not socket.is_output else None
    return link.from_socket if link is not None else socket


def source(socket, frames):
    """Follow routing and group interfaces to a producer or socket default."""
    while True:
        socket = linked_source(socket)
        if not socket.is_output:
            return socket, frames
        node = socket.node
        if node.mute:
            return socket, frames
        if node.type == 'REROUTE':
            if active_link(node.inputs[0]) is None:
                return socket, frames
            socket = node.inputs[0]
        elif node.type == 'GROUP' and node.node_tree:
            target = group_socket(group_output(node), socket)
            if target is None or target.type != socket.type or linked_source(target).type != target.type:
                return socket, frames
            socket, frames = target, (*frames, node)
        elif node.type == 'GROUP_INPUT' and frames:
            target = group_socket(frames[-1], socket)
            if target is None or target.type != socket.type or linked_source(target).type != target.type:
                return socket, frames
            socket, frames = target, frames[:-1]
        else:
            return socket, frames


def constant(socket, size):
    if socket.node.mute or (socket.is_output and socket.node.type not in ('RGB', 'VALUE')):
        return None
    if not hasattr(socket, 'default_value') or socket.type not in ('RGBA', 'VALUE', 'INT', 'BOOLEAN'):
        return None
    value = socket.default_value
    if socket.type == 'RGBA':
        color = tuple(value[:3])
        if size == 3:
            return color
        # The custom compiler performs this conversion on the GPU. Keep that
        # path for colour to scalar links.
        return None
    scalar = float(value)
    return scalar if size == 1 else (scalar,) * 3


def texture(socket, frames, size, uv0_attributes):
    node = socket.node
    if size == 1:
        # The table reads the red channel for scalar images.
        if not socket.is_output or node.mute or not (
            (node.type == 'SEPARATE_COLOR' and node.mode == 'RGB' and socket.name == 'Red')
            or (node.type == 'SEPRGB' and socket.name == 'R')
        ):
            return None
        socket, frames = source(node.inputs[0], frames)
        node = socket.node
    if not socket.is_output or node.mute or node.type != 'TEX_IMAGE':
        return None
    if (socket.name != 'Color' or node.image is None or image_color_operation(node) is not None
            or node.extension == 'CLIP' or node.projection != 'FLAT' or node.interpolation not in ('Linear', 'Closest')):
        return None
    from .geometry import uv_attribute
    uv, _ = source(node.inputs['Vector'], frames)
    if uv == node.inputs['Vector']:
        attribute = uv_attribute()
    elif uv.is_output and not uv.node.mute and not getattr(uv.node, 'from_instancer', False):
        if uv.node.type == 'UVMAP':
            attribute = uv_attribute(uv.node.uv_map or None)
        elif uv.node.type == 'TEX_COORD' and uv.name == 'UV':
            attribute = uv_attribute()
        else:
            return None
    else:
        return None
    if attribute not in uv0_attributes:
        return None
    if size == 1 and node.image.colorspace_settings.name not in ('Non-Color', 'Linear Rec.709'):
        return None
    return node


def principled(node, frames, engine, uv0_attributes):
    # These sockets change the model, require a frame conversion, or carry
    # approximations that the custom exporter must still report.
    for name in ('Normal', 'Coat Normal', 'Tangent'):
        if active_link(node.inputs[name]) is not None:
            return None
    if any(nonzero_input(node.inputs[name]) for name in (*PRINCIPLED_UNSUPPORTED, 'Subsurface Weight')):
        return None

    # The custom exporter uses separate dielectric and metal lobes for
    # linked or fractional metallic. At the pure-metal endpoint it uses
    # unit specular weight and white edge tint.
    metallic = metallic_endpoint(node.inputs['Metallic'])
    if metallic is None or principled_distribution_issue(node, engine, metallic):
        return None

    inputs = {}
    for name, field, size in PRINCIPLED_INPUTS:
        socket, value_frames = source(node.inputs[name], frames)
        value = constant(socket, size)
        if value is None:
            if field == 'transmission_weight':
                return None  # A varying transmission boundary stays custom.
            value = texture(socket, value_frames, size, uv0_attributes)
            if value is None:
                return None
        else:
            upper = math.inf if field in ('emission_color', 'emission_luminance', 'specular_ior', 'coat_ior') else 1.
            channels = value if size == 3 else (value,)
            if any(not math.isfinite(v) or not 0. <= v <= upper for v in channels):
                return None
            if field in ('specular_ior', 'coat_ior') and value == 0.:
                return None
        inputs[field] = value

    level = constant(source(node.inputs['Specular IOR Level'], frames)[0], 1)
    thin = constant(source(node.inputs['Thin Wall'], frames)[0], 1)
    if level is None or not math.isfinite(level) or not 0. <= level <= 1. or thin not in (0., 1.):
        return None
    inputs['specular_weight'] = 1. if metallic else 2. * level
    inputs['geometry_thin_walled'] = bool(thin)
    if metallic:
        inputs['specular_color'] = (1., 1., 1.)
    base = inputs['base_color']
    # Floating-point images can exceed one. EEVEE bounds transmission tint,
    # which requires the generated shader when the table cannot clamp it.
    if (engine == 'EEVEE' and inputs['transmission_weight'] != 0.
            and not isinstance(base, tuple) and base.image.is_float):
        return None
    # The renderer applies sqrt(base) per solid interface and base per sheet.
    if isinstance(base, tuple) or inputs["transmission_weight"] != 0.:
        inputs["transmission_color"] = base
    return inputs


def surface(socket, frames, engine, uv0_attributes, memo):
    socket, frames = source(socket, frames)
    key = socket.as_pointer(), tuple(frame.as_pointer() for frame in frames)
    if key not in memo:
        memo[key] = recognize_surface(socket, frames, engine, uv0_attributes, memo)
    return memo[key]


def recognize_surface(socket, frames, engine, uv0_attributes, memo):
    node = socket.node
    if not socket.is_output or node.mute:
        return None
    if node.type == 'BSDF_PRINCIPLED':
        return principled(node, frames, engine, uv0_attributes)
    if node.type != 'MIX_SHADER':
        return None
    factor = constant(source(node.inputs[0], frames)[0], 1)
    if factor is None or not math.isfinite(factor):
        return None
    if factor <= 0. or factor >= 1.:
        return surface(node.inputs[1 if factor <= 0. else 2], frames, engine, uv0_attributes, memo)
    first = surface(node.inputs[1], frames, engine, uv0_attributes, memo)
    second = surface(node.inputs[2], frames, engine, uv0_attributes, memo)
    if first is None or second is None:
        return None
    if first == second:
        return first
    changed = {field for field in first.keys() | second.keys()
               if first.get(field) != second.get(field)}
    if changed == {'geometry_opacity'}:
        a, b = first['geometry_opacity'], second['geometry_opacity']
        if isinstance(a, float) and isinstance(b, float):
            return dict(first, geometry_opacity=a * (1. - factor) + b * factor)

    # An opaque, unlayered dielectric's diffuse response is linear in albedo.
    # Its shared reflection lobe is independent of that albedo.
    if changed <= {'base_color', 'transmission_color'} and first['geometry_opacity'] == 1.:
        if all(first[field] == 0. for field in ('base_metalness', 'transmission_weight', 'coat_weight', 'fuzz_weight')):
            a, b = first['base_color'], second['base_color']
            if isinstance(a, tuple) and isinstance(b, tuple):
                color = tuple(x * (1. - factor) + y * factor for x, y in zip(a, b))
                return dict(first, base_color=color, transmission_color=color)
    return None


def translate(compiler, output, uv0_attributes):
    if output is None or active_link(output.inputs['Displacement']) is not None:
        return None
    compiler.validate_graph(output)
    inputs = surface(output.inputs['Surface'], (), compiler.engine, uv0_attributes, memo={})
    if inputs is None:
        return None
    # Resolve texture assets only after the whole graph qualifies.
    try:
        for field, value in inputs.items():
            if not isinstance(value, (tuple, float, bool)):
                image = compiler.image_input(value)
                if not isinstance(image, str):
                    return None
                inputs[field] = {'image': image}
    except UnsupportedMaterial:
        return None
    return inputs
