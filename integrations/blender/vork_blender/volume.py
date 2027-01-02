# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower numeric Blender volume closures to authored homogeneous coefficients."""
import math

import numpy as np

from .sockets import active_link, muted_input, scalar_weights, ShaderMix
from . import numeric_nodes
from .light_graph import Evaluator, UnsupportedLight


def density_estimate(socket, budget=None, cancelled=lambda: False):
    """Propagate normalized noise through simple density controls before averaging."""
    direct = budget is None
    if direct:
        budget = [128]
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError("cyclic or complex volume density graph")

    def estimate(inp):
        return density_estimate(inp, budget, cancelled)

    link = active_link(socket)
    if not link:
        value = socket.default_value
        if socket.type == 'RGBA':
            if not value[0] == value[1] == value[2]:
                raise ValueError('non-grey density control')
            return value[0]
        return float(value)
    node = link.from_node
    if not node.mute:
        if node.type == 'TEX_NOISE' and node.normalize and node.noise_type == 'FBM':
            if direct or node.noise_dimensions != '3D' or any(active_link(i) for i in node.inputs):
                return .5
            from .noise_probe import CONTROLS, samples
            values = tuple(float(node.inputs[k].default_value) for k in CONTROLS)
            result = samples(values, link.from_socket.name, cancelled)
        elif node.type == 'BRIGHTCONTRAST' or (node.type == 'MATH' and node.operation in ('ADD', 'MULTIPLY', 'SUBTRACT')):
            graph = numeric_nodes.program(node, link.from_socket)
            result = numeric_nodes.evaluate(node, graph, estimate, np.float32, arrays=np)
        else:
            raise ValueError(f'{node.name}: cannot estimate density')
        # Keep scalar samples as columns to broadcast against RGB. Average
        # across positions only at the density socket, after all clipping.
        if socket.type != 'RGBA' and np.ndim(result) == 2 and result.shape[1] == 3:
            result = (result @ np.array(scalar_weights(link.from_socket.type)))[:, None]
        return result
    raise ValueError(f'{node.name}: cannot estimate density')


def homogeneous(socket, *, approximate=None, cancelled=lambda: False, report=None):
    """Return a medium-only program. A supplied report opts into density estimates."""
    cache = {}
    evaluator = Evaluator()

    def visit(inp):
        output = active_link(inp).from_socket
        node = output.node
        key = tuple(evaluator.frames), output
        if key not in cache:
            if len(cache) >= 256:
                raise ValueError("volume closure graph exceeds 256 nodes")
            cache[key] = None
            try:
                cache[key] = closure(node, visit, approximate, cancelled, evaluator, report, inp)
            except UnsupportedVolume as error:
                if report is None:
                    raise
                report(node, 'Volume', str(error), 'omit this volume branch and retain its siblings')
                cache[key] = coefficients()
        if cache[key] is None:
            raise ValueError("cyclic volume closure graph")
        return cache[key]

    return visit(socket)


class UnsupportedVolume(ValueError):
    pass


def closure(node, visit, approximate, cancelled, evaluator, report, socket):

    def refuse(field, reason):
        raise UnsupportedVolume(
            f'{node.name!r}.{field}: Volume export not supported: {reason}; '
            'use a single volume node with unlinked constant numeric inputs, '
            'clear volume attribute names and disable blackbody emission; '
            'use a closed mesh for finite fog, or disconnect Volume for a '
            'surface-only export; see vork help fog')

    if node.mute or node.type == 'REROUTE':
        target = muted_input(active_link(socket).from_socket) if node.mute else node.inputs[0]
        if target is None:
            refuse('Volume', 'muted output has no bypass')
        return visit(target) if active_link(target) else coefficients()
    if node.type in ('GROUP', 'GROUP_INPUT'):
        return evaluator.group(node, active_link(socket).from_socket,
                               lambda target: visit(target) if active_link(target) else coefficients())
    if node.type in ('ADD_SHADER', 'MIX_SHADER'):
        def factor_value(factor):
            try:
                return evaluator.value(factor)
            except UnsupportedLight as error:
                if report is None:
                    refuse(factor.name, str(error))
                amount = factor.default_value
                report(node, factor.name, str(error), f'constant volume mix factor {amount:g}')
                return amount

        terms = ShaderMix.read(node).weighted(factor_value)
        parts = [(w, visit(i)[1]) for w, i in terms if active_link(i)]
        phases = [(w * sum(v['scattering']), v['anisotropy']) for w, v in parts if any(v['scattering'])]
        anisotropy = phases[0][1] if phases else 0.
        if any(g != anisotropy for _, g in phases):
            if report is None:
                refuse('Volume', 'multiple scattering phases')
            # Henyey-Greenstein g is the mean cosine. Preserve the first
            # angular moment when reducing different phases to one.
            anisotropy = sum(w*g for w, g in phases) / sum(w for w, _ in phases)
            report(node, 'Volume', 'different scattering phases share one medium',
                   'use scattering-weighted mean anisotropy')
        combined = {k: [sum(w*v[k][i] for w, v in parts) for i in range(3)]
                    for k in ('scattering', 'absorption', 'emission')}
        if any(c > 3.4028234663852886e38 for v in combined.values() for c in v):
            refuse('Volume', 'sum exceeds shader range')
        return coefficients(**combined, anisotropy=anisotropy)
    if node.type not in ('PRINCIPLED_VOLUME', 'VOLUME_SCATTER', 'VOLUME_ABSORPTION', 'VOLUME_COEFFICIENTS', 'EMISSION'):
        refuse('Volume', f'{node.type} is not a homogeneous volume closure')
    if node.type in ('VOLUME_SCATTER', 'VOLUME_COEFFICIENTS') and node.phase != 'HENYEY_GREENSTEIN':
        if report is None:
            refuse('Phase', 'only Henyey-Greenstein scattering is represented')
        report(node, 'Phase', f'{node.phase} is unavailable',
               'Henyey-Greenstein with source anisotropy where enabled, isotropic otherwise')

    def value(name, width=1):
        inp = node.inputs[name]
        try:
            raw = evaluator.value(inp)
        except UnsupportedLight as error:
            if approximate is not None and name == 'Density':
                try:
                    raw = float(np.mean(density_estimate(inp, cancelled=cancelled)))
                except ValueError as unavailable:
                    if report is None:
                        raise
                    raw = inp.default_value
                    report(node, name, str(unavailable), 'use the volume density default')
                else:
                    approximate[node.name] = raw
            elif report is not None:
                raw = inp.default_value
                report(node, name, str(error), 'use the volume socket default')
            else:
                refuse(name, str(error))
        result = list(raw[:width]) if width > 1 else [float(raw)]
        if any(not math.isfinite(v) or abs(v) > 3.4028234663852886e38 for v in result):
            refuse(name, 'coefficients must be finite shader floats')
        if name != 'Anisotropy' and any(v < 0 for v in result):
            refuse(name, 'coefficients must be nonnegative')
        return result if width > 1 else result[0]

    scattering = absorption = emission = [0., 0., 0.]
    anisotropy = 0.
    if node.type == 'PRINCIPLED_VOLUME':
        for name in ('Density Attribute', 'Color Attribute', 'Temperature Attribute'):
            inp = node.inputs[name]
            if active_link(inp) or inp.default_value:
                if report is None:
                    refuse(name, 'attribute-driven coefficients are not homogeneous')
                report(node, name, 'volume attributes are unavailable on a homogeneous mesh',
                       'use the independent numeric inputs without this attribute')
        if value('Blackbody Intensity') != 0:
            if report is None:
                refuse('Blackbody Intensity', 'use constant Emission Color and Emission Strength instead')
            report(node, 'Blackbody Intensity', 'thermal emission is unavailable in a homogeneous volume',
                   'keep the independent Emission Color and Strength')
        color = value('Color', 3)
        density = value('Density')
        absorption_color = value('Absorption Color', 3)
        scattering = [density * c for c in color]
        absorption = [density * max(1-c, 0) * max(1-math.sqrt(a), 0)
                      for c, a in zip(color, absorption_color)]
        emission = [value('Emission Strength') * c for c in value('Emission Color', 3)]
        anisotropy = value('Anisotropy')
    elif node.type == 'EMISSION':
        emission = [value('Strength') * c for c in value('Color', 3)]
    elif node.type in ('VOLUME_SCATTER', 'VOLUME_COEFFICIENTS'):
        if node.type == 'VOLUME_COEFFICIENTS':
            scattering = value('Scatter Coefficients', 3)
            absorption = value('Absorption Coefficients', 3)
            emission = value('Emission Coefficients', 3)
        else:
            density = value('Density')
            scattering = [density * c for c in value('Color', 3)]
        if node.inputs.get('Anisotropy') and node.inputs['Anisotropy'].enabled:
            anisotropy = value('Anisotropy')
    else:
        density = value('Density')
        absorption = [density * max(1-c, 0) for c in value('Color', 3)]
    if not -1 < anisotropy < 1:
        refuse('Anisotropy', 'set anisotropy strictly between -1 and 1')
    if any(not math.isfinite(v) or v > 3.4028234663852886e38
           for v in scattering + absorption + emission):
        refuse('Volume', 'reduce density or emission strength to keep coefficients finite')

    return coefficients(scattering, absorption, emission, anisotropy)


def coefficients(scattering=None, absorption=None, emission=None, anisotropy=0.):
    return medium_program(), dict(scattering=scattering or [0.]*3, absorption=absorption or [0.]*3,
                                  emission=emission or [0.]*3, anisotropy=anisotropy)


def medium_program(clipped=False):
    extra = mask = factor = ''
    if clipped:
        extra = 'float3 direction; float3 eye; float start_depth; float end_depth;'
        mask = """float depth = dot(ctx.world_position-inputs.eye, inputs.direction);
    float mask = depth >= inputs.start_depth && depth <= inputs.end_depth ? 1.0 : 0.0;"""
        factor = ' * mask'
    return f"""import vork;
struct Inputs {{ float3 scattering; float3 absorption; float3 emission; float anisotropy; {extra} }};
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {{
    {mask}
    MediumCoefficients c;
    c.scattering = inputs.scattering{factor};
    c.absorption = inputs.absorption{factor};
    c.emission = inputs.emission{factor};
    c.anisotropy = inputs.anisotropy;
    return c;
}}
"""


def empty_volume(socket, pending=None):
    """Prove a connected shader has no volume closure under Cycles semantics.

    Cycles svm_node_closure_bsdf skips every BSDF/BSSRDF outside surface
    evaluation. Unknown closures remain unsupported, including node groups.
    """
    link = active_link(socket)
    if link is None:
        return True
    node = link.from_node
    pending = set() if pending is None else pending
    key = node.as_pointer(), link.from_socket.identifier
    if key in pending:
        return False
    pending.add(key)
    try:
        if node.mute:
            return any(connection.to_socket == link.from_socket
                       and empty_volume(connection.from_socket, pending)
                       for connection in node.internal_links)
        if node.type == 'REROUTE':
            return empty_volume(node.inputs[0], pending)
        if node.type in ('MIX_SHADER', 'ADD_SHADER'):
            return all(empty_volume(inp, pending) for inp in node.inputs if inp.type == 'SHADER')
        return node.type.startswith('BSDF_') or node.type == 'SUBSURFACE_SCATTERING'
    finally:
        pending.remove(key)
