# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate constant Cycles light graphs; name every context-dependent substitution."""
import math
from struct import Struct
from . import numeric_nodes
from .blackbody import blackbody
from .sockets import active_link, convert_constant, group_input, muted_input, ShaderMix


_FLOAT = Struct('f')


def f32(value):
    # Round before discrete operations (comparisons, floor, stepped ranges).
    result = _FLOAT.unpack(_FLOAT.pack(value))[0]
    if not math.isfinite(result):
        raise UnsupportedLight('node output outside finite float32 range')
    return result


def finite_f32(value):
    return abs(value) <= float.fromhex('0x1.fffffep127')


class UnsupportedLight(ValueError):
    pass


class Evaluator:
    def __init__(self, on_substitution=None):
        self.warn = on_substitution
        self.completed = {}
        self.pending = set()
        self.frames = []

    def group(self, node, output, evaluate):
        with group_input(self.frames, output) as target:
            if target is None:
                raise UnsupportedLight(f'{node.name}.{output.name}: missing group interface')
            return evaluate(target)

    def value(self, socket):
        link = active_link(socket)
        if link is None:
            return socket.default_value
        node, output = link.from_node, link.from_socket
        # Cache before conversion. A single RGB output can drive both
        # emission color and scalar strength in the same graph.
        value = self.cached('value', output, self.output, node, output)
        value = convert_constant(value, output.type, socket.type)
        return f32(value) if isinstance(value, (int, float)) else value

    def cached(self, mode, socket, evaluate, *args):
        key = mode, tuple(self.frames), socket.as_pointer()
        if key in self.completed:
            return self.completed[key]
        if key in self.pending:
            raise UnsupportedLight(f'{socket.node.name}.{socket.name}: cyclic graph')
        self.pending.add(key)
        try:
            try:
                result = evaluate(*args)
                if mode == 'value':
                    components = (result,) if isinstance(result, (float, int)) else result
                    if not all(finite_f32(x) for x in components):
                        raise UnsupportedLight(f'{socket.node.name}.{socket.name}: node output outside finite float32 range')
            except UnsupportedLight:
                raise
            except (ArithmeticError, ValueError, RecursionError) as error:
                raise UnsupportedLight(f'{socket.node.name}.{socket.name}: {error}') from error
            self.completed[key] = result
            return result
        finally:
            self.pending.remove(key)

    def output(self, n, output):
        def v(i): return self.value(n.inputs[i])
        if n.mute:
            source = muted_input(output)
            if source is not None:
                return convert_constant(self.value(source), source.type, output.type)
            raise UnsupportedLight(f'{n.name}.{output.name}: muted node has no bypass')
        if n.type in ('GROUP', 'GROUP_INPUT'):
            return self.group(n, output, self.value)
        if n.type == 'REROUTE': return v(0)
        if n.type in ('VALUE', 'RGB'): return output.default_value
        if n.type == 'BLACKBODY': return blackbody(float(v('Temperature')))
        if n.type == 'LIGHT_FALLOFF':
            if output.name == 'Quadratic':
                strength, smooth = self.quadratic(n)
                if smooth == 0.: return strength
            raise UnsupportedLight(f'{n.name}.{output.name}: nonquadratic or smoothed falloff depends on receiver distance')
        graph = numeric_nodes.program(n, output)
        if graph is not None:
            return numeric_nodes.evaluate(n, graph, self.value, f32)
        raise UnsupportedLight(f'{n.name}.{output.name}: {n.type} depends on ray context or is unsupported')

    def quadratic(self, node):
        smooth = float(self.value(node.inputs['Smooth']))
        if not math.isfinite(smooth) or smooth < 0:
            raise UnsupportedLight(f'{node.name}: invalid falloff smoothing')
        return float(self.value(node.inputs['Strength'])), smooth

    def emission_input(self, socket):
        return self.cached('emission', socket, self._emission_input, socket)

    def _emission_input(self, socket):
        """Factor a quadratic distance term out of the emission strength."""
        # Follow pass-throughs to find distance factors, but evaluate ordinary
        # inputs at the destination so its conversion and default survive.
        destination = socket
        seen = set()
        while (link := active_link(socket)) is not None:
            node = link.from_node
            key = node.as_pointer(), link.from_socket.identifier
            if key in seen:
                raise UnsupportedLight(f'{node.name}: cyclic light strength')
            seen.add(key)
            if node.mute:
                bypass = muted_input(link.from_socket)
                if bypass is None:
                    break
                socket = bypass
                continue
            if node.type == 'MATH' and node.operation == 'MULTIPLY' and not node.use_clamp:
                a, sa = self.emission_input(node.inputs[0])
                b, sb = self.emission_input(node.inputs[1])
                if sa and sb:
                    raise UnsupportedLight(f'{node.name}: product of two distance falloffs')
                if not all(isinstance(x, (float,int)) for x in (a,b)):
                    raise UnsupportedLight(f'{node.name}: colour/vector-to-scalar conversion is unsupported')
                return f32(a*b), sa or sb
            if node.type == 'LIGHT_FALLOFF' and link.from_socket.name == 'Quadratic':
                return self.quadratic(node)
            if node.type != 'REROUTE':
                break
            socket = node.inputs[0]
        socket = destination
        try:
            return self.value(socket), 0.
        except UnsupportedLight as error:
            if self.warn is None or socket.type == "SHADER":
                raise
            # An unsupported multiplier must not discard the other factors.
            # For an emission socket use its own authored fallback instead.
            if socket.node.type == 'MATH' and socket.node.operation == 'MULTIPLY':
                self.warn(str(error), 'omit this modulation; retain the other emission factors')
                return 1., 0.
            self.warn(str(error), f'use {socket.node.name}.{socket.name} default; preserve independent emission inputs')
            return socket.default_value, 0.

    def distance_mix(self, socket):
        """Factor a root Mix with one empty closure into a local-light window."""
        edge = active_link(socket)
        if edge is None:
            return None
        mix = edge.from_node
        if mix.mute or mix.type != 'MIX_SHADER':
            return None
        factor, left, right = mix.inputs[:3]
        left_active = active_link(left) is not None
        right_active = active_link(right) is not None
        factor_edge = active_link(factor)
        if left_active == right_active or factor_edge is None:
            return None
        mapping = factor_edge.from_node
        if mapping.mute or mapping.type != 'MAP_RANGE' or mapping.data_type != 'FLOAT':
            return None
        curve = mapping.interpolation_type.lower()
        if curve not in ('linear', 'smoothstep', 'smootherstep'):
            return None
        source = mapping.inputs[0]
        scale = 1.
        link = active_link(source)
        if link is not None and link.from_node.type == 'MATH':
            math_node = link.from_node
            if math_node.mute or math_node.use_clamp or math_node.operation not in ('DIVIDE', 'MULTIPLY'):
                return None
            source, divisor = math_node.inputs[:2]
            value = float(self.value(divisor))
            if not (value > 0 and math.isfinite(value)):
                return None
            scale = value if math_node.operation == 'DIVIDE' else 1. / value
            link = active_link(source)
        if link is None:
            return None
        if link.from_node.mute or link.from_node.type != 'LIGHT_PATH' or link.from_socket.name != 'Ray Length':
            return None
        lo, hi, a, b = (float(self.value(i)) for i in mapping.inputs[1:5])
        if hi < lo:
            lo, hi, a, b = hi, lo, b, a
        if not (0 <= lo < hi and math.isfinite(hi * scale) and {a, b} == {0., 1.}):
            return None
        side = 'near' if right_active == (b == 1.) else 'far'
        return (left if left_active else right), {
            side + '_start': lo * scale, side + '_end': hi * scale, 'curve': curve}

    def shader(self, socket):
        return self.cached('shader', socket, self._shader, socket)

    def _shader(self, socket):
        edge = active_link(socket)
        if edge is None: return [0.,0.,0.], 0.
        if edge.from_socket.type != 'SHADER':
            rgb, smooth = self.emission_input(socket)
            return list(convert_constant(rgb, edge.from_socket.type, 'SHADER')[:3]), smooth
        n = edge.from_node
        if n.mute:
            output = edge.from_socket
            source = muted_input(output)
            if source is not None:
                return self.shader(source)
            raise UnsupportedLight(f'{n.name}.{output.name}: muted shader has no bypass')
        if n.type in ('GROUP', 'GROUP_INPUT'):
            return self.group(n, edge.from_socket, self.shader)
        if n.type == 'REROUTE': return self.shader(n.inputs[0])
        if n.type == 'EMISSION':
            rgb, color_smooth = self.emission_input(n.inputs['Color'])
            if isinstance(rgb, (float,int)): rgb = [rgb]*3
            strength, smooth = self.emission_input(n.inputs['Strength'])
            if not isinstance(strength, (float,int)):
                raise UnsupportedLight(f'{n.name}: colour/vector-to-scalar conversion is unsupported')
            if color_smooth and smooth:
                raise UnsupportedLight(f'{n.name}: product of two distance falloffs')
            return [float(c)*strength for c in rgb[:3]], smooth or color_smooth
        if n.type in ('MIX_SHADER', 'ADD_SHADER'):
            def factor_value(factor):
                try:
                    return self.value(factor)
                except UnsupportedLight as error:
                    if self.warn is None:
                        raise
                    link = active_link(factor)
                    if link and not link.from_node.mute and link.from_node.type == 'LIGHT_PATH':
                        kind = link.from_socket.name
                        if kind in ('Is Diffuse Ray', 'Is Glossy Ray', 'Is Camera Ray', 'Is Transmission Ray'):
                            self.warn(str(error), f'{kind}: use the diffuse illumination branch for all rays')
                            return float(kind == 'Is Diffuse Ray')
                    self.warn(str(error), 'use the Mix Shader factor default and retain both emission branches')
                    return factor.default_value

            terms = ShaderMix.read(n).weighted(factor_value)
            if len(terms) == 1:
                return self.shader(terms[0][1])
            (a, left), (b, right) = terms
            return self.combine(self.shader(left), self.shader(right), a, b)
        raise UnsupportedLight(f'{n.name}.Surface: {n.type} shader is unsupported')

    @staticmethod
    def combine(left, right, a, b):
        x, sx = left
        y, sy = right
        if any(x) and any(y) and sx != sy:
            raise UnsupportedLight('emission branches have different receiver distance falloffs')
        return [a*i+b*j for i,j in zip(x,y)], sx if any(x) else sy


def translate(data, *, on_substitution=None, target='CYCLES'):
    """Node emission multiplies datablock power/colour, as in Cycles light sync."""
    from .lights import energy, color
    result = dict(color=color(data), energy=energy(data))
    if data.use_temperature:
        result['temperature'] = float(data.temperature)
    if not data.use_nodes or data.node_tree is None: return result
    try:
        output = data.node_tree.get_output_node(target)
        if output is None: raise UnsupportedLight('no active Light Output for the source engine')
        evaluator = Evaluator(on_substitution)
        surface = output.inputs['Surface']
        try:
            fade = evaluator.distance_mix(surface) if data.type != 'SUN' else None
        except UnsupportedLight:
            fade = None  # The normal graph walk reports the unsupported input.
        if fade:
            surface, result['attenuation'] = fade
        rgb, smooth = evaluator.shader(surface)
        if smooth and data.type == "SUN":
            raise UnsupportedLight("distance smoothing applies only to local lights")
        combined = [a*b for a,b in zip(result['color'], rgb)]
        if not all(finite_f32(c) and c >= 0 for c in [*rgb, *combined, smooth]):
            raise UnsupportedLight('emission and falloff must be nonnegative finite float32 values')
    except (UnsupportedLight, ValueError, OverflowError) as error:
        if on_substitution is None: raise
        on_substitution(str(error), 'unit-white node emission; retain datablock energy, exposure, colour and temperature')
    else:
        if smooth: result['falloff_smooth'] = smooth
        result['color'] = combined
    return result
