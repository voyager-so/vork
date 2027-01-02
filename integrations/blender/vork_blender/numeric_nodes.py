# SPDX-License-Identifier: GPL-3.0-or-later
"""Numeric socket programs shared by surface, light and world translation."""
from functools import lru_cache
import math
from typing import NamedTuple

from .sockets import scalar_weights


class Instruction(NamedTuple):
    op: str
    type: str
    inputs: tuple = ()
    payload: object = None


# Each primitive consumes scalar operands. Vector inputs use the same program
# independently per lane, including guards for degenerate ranges.
OPS = {
    'gamma': ('({1}==0.?1.:({0}>0.?pow({0},{1}):{0}))', lambda x,g: 1. if not g else x**g if x>0 else x),
    'sqrt': ('sqrt({})', math.sqrt),
    'abs': ('abs({})', abs),
    'frac': ('frac({})', lambda x: x-math.floor(x)),
    'le': ('({}<={}?1.:0.)', lambda x,y: float(x <= y)),
    'equal': ('({}=={}?{}:{})', lambda x, y, a, b: a if x == y else b),
    'positive': ('({}>0.?{}:{})', lambda x, a, b: a if x > 0 else b),
    'add': ('({}+{})', lambda a, b: a+b),
    'sub': ('({}-{})', lambda a, b: a-b),
    'mul': ('({}*{})', lambda a, b: a*b),
    'div': ('({1}!=0.?{0}/{1}:0.)', lambda a, b: a/b if b else 0.),
    'min': ('min({},{})', min),
    'max': ('max({},{})', max),
    'floor': ('floor({})', math.floor),
}


# The third Math operand is meaningful only for ternary operations. The
# Slang library exposes a fixed three-argument ABI for the same operations.
def power(a, b):
    if b == 0:
        return 1.
    if a == 0 or (a < 0 and b != math.trunc(b)):
        return 0.
    return a**b


UNARY = {
    'ABSOLUTE': abs, 'FLOOR': math.floor, 'CEIL': math.ceil,
    'FRACT': lambda a: a-math.floor(a), 'TRUNC': math.trunc,
    'SINE': math.sin, 'COSINE': math.cos, 'TANGENT': math.tan,
    'ARCTANGENT': math.atan, 'SQRT': lambda a: math.sqrt(max(a, 0.)),
    'SIGN': lambda a: (a > 0) - (a < 0), 'RADIANS': math.radians,
    'DEGREES': math.degrees, 'EXPONENT': math.exp,
    'INVERSE_SQRT': lambda a: 1./math.sqrt(a) if a > 0 else 0.,
    'ARCSINE': lambda a: math.asin(min(1., max(-1., a))),
    'ARCCOSINE': lambda a: math.acos(min(1., max(-1., a))),
    'SINH': math.sinh, 'COSH': math.cosh, 'TANH': math.tanh,
}
BINARY = {
    'ADD': lambda a,b: a+b, 'SUBTRACT': lambda a,b: a-b, 'MULTIPLY': lambda a,b: a*b,
    'DIVIDE': lambda a,b: a/b if b else 0., 'MINIMUM': min, 'MAXIMUM': max,
    'LESS_THAN': lambda a,b: float(a<b), 'GREATER_THAN': lambda a,b: float(a>b),
    'POWER': power, 'MODULO': lambda a,b: math.fmod(a,b) if b else 0.,
    'LOGARITHM': lambda a,b: math.log(a,b) if a>0 and b>0 and b!=1 else 0.,
    'ARCTAN2': lambda a,b: math.atan2(a,b) if a or b else 0.,
}
COMPOSITE = {'COMPARE', 'ROUND', 'PINGPONG', 'SMOOTH_MIN', 'SMOOTH_MAX', 'MULTIPLY_ADD'}
MATH_OPERATIONS = frozenset(UNARY) | BINARY.keys() | COMPOSITE | {'FLOORED_MODULO', 'SNAP', 'WRAP'}


def math_value(operation, a, b, c, rounded):
    if operation in UNARY:
        return UNARY[operation](a)
    if operation in BINARY:
        return BINARY[operation](a,b)
    if operation == 'WRAP':
        span = rounded(b-c)
        return a-rounded(span*math.floor(rounded(rounded(a-c)/span))) if span else c
    if operation in ('SNAP', 'FLOORED_MODULO'):
        if not b:
            return 0.
        multiple = rounded(math.floor(rounded(a/b))*b)
        return multiple if operation == 'SNAP' else a-multiple
    raise ValueError(f'unknown Math operation {operation}')


class Program(NamedTuple):
    code: tuple
    outputs: tuple
    record: Instruction | None = None


def program(node, output):
    # Never retain Blender objects across data-block edits or file loads.
    if node.type == 'VECT_MATH':
        if node.operation not in MATH_OPERATIONS and node.operation not in (
                'FRACTION', 'NORMALIZE', 'LENGTH', 'SCALE', 'DISTANCE', 'DOT_PRODUCT', 'PROJECT',
                'CROSS_PRODUCT', 'FACEFORWARD', 'REFLECT', 'REFRACT'):
            return None
        return build(node.type, node.operation, vector=True)
    if node.type == 'MATH' and node.operation in MATH_OPERATIONS:
        return build(node.type, node.operation, limit=node.use_clamp)
    if node.type in ('COMBXYZ', 'COMBRGB', 'INVERT', 'GAMMA', 'BRIGHTCONTRAST', 'HUE_SAT'):
        return build(node.type)
    if node.type in ('SEPXYZ', 'SEPRGB'):
        return build(node.type, list(node.outputs).index(output), vector=node.type == 'SEPXYZ')
    if node.type == 'NORMAL':
        return build(node.type, output.name)
    if node.type in ('COMBINE_COLOR', 'SEPARATE_COLOR'):
        graph = build(node.type, node.mode)
        if node.type == 'SEPARATE_COLOR':
            return graph._replace(outputs=(graph.outputs[list(node.outputs).index(output)],))
        return graph
    if node.type in ('MIX', 'MIX_RGB'):
        if node.type == 'MIX_RGB':
            return build(node.type, node.blend_type, limit=node.use_clamp, clamp_factor=True)
        if node.data_type == 'RGBA':
            return build(node.type, node.blend_type, limit=node.clamp_result, clamp_factor=node.clamp_factor)
        if node.data_type in ('FLOAT', 'VECTOR'):
            return build(node.type, node.factor_mode, vector=node.data_type == 'VECTOR', clamp_factor=node.clamp_factor)
    if node.type == 'MAP_RANGE':
        return build(node.type, node.interpolation_type, node.data_type == 'FLOAT_VECTOR', node.clamp)
    if node.type == 'CLAMP':
        return build(node.type, node.clamp_type)
    if node.type == 'RGBTOBW':
        return build(node.type)
    return None


@lru_cache(maxsize=128)
def build(kind, mode=None, vector=False, limit=False, clamp_factor=False):
    code = []
    sources = {}
    record = None

    def emit(op, *args, payload=None):
        if any(code[source].type != 'float' for source in args):
            raise TypeError(f'{op} requires scalar operands')
        code.append(Instruction(op, 'float', args, payload))
        return len(code)-1

    def literal(value):
        return emit('constant', payload=float(value))

    def channel(index, lane=None):
        if index not in sources:
            source_type = 'float' if lane is None else 'vector' if vector else 'color'
            sources[index] = len(code)
            code.append(Instruction('input', source_type, payload=index))
        source = sources[index]
        if lane is None:
            return source
        if code[source].type not in ('vector', 'color'):
            raise TypeError(f'cannot extract component {lane} from scalar input {index}')
        code.append(Instruction('component', 'float', (source,), lane))
        return len(code)-1

    def clamp(x, a, b):
        return emit('min', emit('max', x, a), b)

    def ordered(x, a, b):
        return clamp(x, emit('min', a, b), emit('max', a, b))

    def map_range(lane):
        start = 0 if lane is None else 6
        x, lo, hi, a, b = (channel(start+i, lane) for i in range(5))
        t = emit('div', emit('sub', x, lo), emit('sub', hi, lo))
        if mode == 'STEPPED':
            steps = emit('max', literal(0), channel(start+5, lane))
            t = emit('div', emit('floor', emit('mul', t, emit('add', steps, literal(1)))), steps)
        elif mode in ('SMOOTHSTEP', 'SMOOTHERSTEP'):
            t = clamp(t, literal(0), literal(1))
            square = emit('mul', t, t)
            if mode == 'SMOOTHSTEP':
                t = emit('mul', square, emit('sub', literal(3), emit('mul', literal(2), t)))
            else:
                p = emit('sub', emit('mul', t, literal(6)), literal(15))
                p = emit('add', emit('mul', t, p), literal(10))
                t = emit('mul', emit('mul', square, t), p)
        elif mode != 'LINEAR':
            raise ValueError(f'unknown Map Range interpolation {mode}')
        value = emit('add', a, emit('mul', emit('sub', b, a), t))
        return ordered(value, a, b) if limit else value

    def combine(h, s, v):
        if mode == 'RGB':
            return h, s, v
        one = literal(1)
        if mode != 'HSL':
            chroma = emit('mul', v, s)
            base = emit('sub', v, chroma)
        else:
            distance = emit('abs', emit('sub', emit('mul', literal(2), v), one))
            chroma = emit('mul', emit('sub', one, distance), s)
            base = emit('sub', v, emit('mul', literal(.5), chroma))

        def component(offset):
            phase = emit('frac', emit('add', h, literal(offset)))
            wave = emit('abs', emit('sub', emit('mul', phase, literal(6)), literal(3)))
            weight = clamp(emit('sub', wave, one), literal(0), one)
            return emit('add', base, emit('mul', weight, chroma))

        return tuple(component(offset) for offset in (0, 2/3, 1/3))

    def separate(r, g, b):
        if mode == 'RGB':
            return r, g, b
        high = emit('max', emit('max', r, g), b)
        low = emit('min', emit('min', r, g), b)
        chroma = emit('sub', high, low)
        def sector(a, b, offset):
            return emit('add', literal(offset), emit('div', emit('sub', a, b), chroma))
        hue = emit('equal', high, g, sector(b, r, 2), sector(r, g, 4))
        hue = emit('equal', high, r, sector(g, b, 0), hue)
        hue = emit('frac', emit('div', hue, literal(6)))
        if mode != 'HSL':
            return hue, emit('div', chroma, high), high
        total = emit('add', high, low)
        divisor = emit('min', total, emit('sub', literal(2), total))
        return hue, emit('div', chroma, divisor), emit('mul', total, literal(.5))

    def weighted(a, b, factor):
        # Preserve the selected endpoint even when a and b differ in magnitude.
        complement = emit('sub', literal(1), factor)
        return emit('add', emit('mul', complement, a), emit('mul', factor, b))

    def mix_color():
        zero, one = literal(0), literal(1)
        start = 6 if kind == 'MIX' else 1
        left, right = [tuple(channel(index, i) for i in range(3)) for index in (start, start+1)]
        factor = channel(0)
        if clamp_factor:
            factor = clamp(factor, zero, one)

        def interpolate(a, b):
            return weighted(a, b, factor)

        if mode in ('HUE', 'SATURATION', 'VALUE', 'COLOR'):
            h, s, v = separate(*left)
            h2, s2, v2 = separate(*right)
            if mode == 'HUE':
                h = emit('equal', s2, zero, h, h2)
            elif mode == 'SATURATION':
                s = emit('equal', s, zero, zero, s2)
            elif mode == 'VALUE':
                v = v2
            else:
                h = emit('equal', s2, zero, h, h2)
                s = emit('equal', s2, zero, s, s2)
            right = combine(h, s, v)

        def blend(a, b):
            if mode == 'DODGE':
                divisor = emit('sub', one, emit('mul', factor, b))
                ratio = emit('min', one, emit('div', a, divisor))
                return emit('equal', a, zero, zero, emit('positive', divisor, ratio, one))
            if mode == 'BURN':
                divisor = emit('add', emit('sub', one, factor), emit('mul', factor, b))
                ratio = emit('div', emit('sub', one, a), divisor)
                return emit('positive', divisor, clamp(emit('sub', one, ratio), zero, one), zero)
            if mode == 'EXCLUSION':
                delta = emit('mul', b, emit('sub', one, emit('mul', literal(2), a)))
                return emit('max', zero, emit('add', a, emit('mul', factor, delta)))
            if mode in ('DARKEN', 'LIGHTEN', 'ADD', 'SUBTRACT', 'MULTIPLY'):
                op = {'DARKEN':'min', 'LIGHTEN':'max', 'ADD':'add', 'SUBTRACT':'sub', 'MULTIPLY':'mul'}[mode]
                b = emit(op, a, b)
            elif mode == 'DIVIDE':
                b = emit('equal', b, zero, a, emit('div', a, b))
            elif mode == 'DIFFERENCE':
                b = emit('abs', emit('sub', a, b))
            elif mode == 'SCREEN':
                b = emit('sub', one, emit('mul', emit('sub', one, a), emit('sub', one, b)))
            elif mode == 'OVERLAY':
                dark = emit('mul', literal(2), emit('mul', a, b))
                light = emit('mul', literal(2), emit('mul', emit('sub', one, a), emit('sub', one, b)))
                b = emit('positive', emit('sub', a, literal(.5)), emit('sub', one, light), dark)
            elif mode == 'SOFT_LIGHT':
                twice = emit('mul', literal(2), b)
                b = emit('mul', a, emit('add', emit('mul', emit('sub', one, twice), a), twice))
            elif mode == 'LINEAR_LIGHT':
                b = emit('sub', emit('add', a, emit('mul', literal(2), b)), one)
            elif mode not in ('MIX', 'HUE', 'SATURATION', 'VALUE', 'COLOR'):
                raise ValueError(f'unknown color mix mode {mode}')
            return interpolate(a, b)

        result = tuple(blend(a,b) for a,b in zip(left,right))
        return tuple(clamp(x, zero, one) for x in result) if limit else result

    def scalar_math(a, b, c):
        # Branches must observe rounded float32 intermediates in both
        # backends. A double-precision subtraction can flip a comparison.
        if mode == 'COMPARE':
            delta = emit('abs', emit('sub', a, b))
            result = emit('le', delta, emit('max', c, literal(2**-23)))
        elif mode == 'ROUND':
            result = emit('floor', emit('add', a, literal(.5)))
        elif mode == 'PINGPONG':
            period = emit('mul', literal(2), b)
            phase = emit('frac', emit('div', emit('sub', a, b), period))
            result = emit('abs', emit('sub', emit('mul', phase, period), b))
        elif mode in ('SMOOTH_MIN', 'SMOOTH_MAX'):
            delta = emit('abs', emit('sub', a, b))
            h = emit('div', emit('max', emit('sub', c, delta), literal(0)), c)
            cube = emit('mul', emit('mul', h, h), h)
            offset = emit('div', emit('mul', cube, c), literal(6))
            result = (emit('sub', emit('min', a, b), offset) if mode == 'SMOOTH_MIN'
                      else emit('add', emit('max', a, b), offset))
        elif mode == 'MULTIPLY_ADD':
            result = emit('add', emit('mul', a, b), c)
        else:
            result = emit('math', a, b, c, payload=('FRACT' if mode == 'FRACTION' else mode, limit))
        if limit and mode in COMPOSITE:
            result = clamp(result, literal(0), literal(1))
        return result

    def vector_math():
        def lanes(i):
            return tuple(channel(i, j) for j in range(3))

        def dot(u, v):
            x, y, z = (emit('mul', a, b) for a, b in zip(u, v))
            return emit('add', emit('add', x, y), z)

        def length(u):
            return emit('sqrt', dot(u, u))

        def unit(u):
            norm = length(u)
            return tuple(emit('div', x, norm) for x in u)

        def scale(u, k):
            return tuple(emit('mul', x, k) for x in u)

        def subtract(u, v):
            return tuple(emit('sub', x, y) for x, y in zip(u, v))

        a = lanes(0)
        if mode == 'LENGTH':
            return (length(a),)
        if mode == 'NORMALIZE':
            return unit(a)
        if mode == 'SCALE':
            return scale(a, channel(3))
        zero = literal(0)
        if mode in UNARY or mode in ('FRACTION', 'ROUND'):
            return tuple(scalar_math(x, zero, zero) for x in a)
        b = lanes(1)
        if mode == 'DISTANCE':
            return (length(subtract(a, b)),)
        if mode == 'DOT_PRODUCT':
            return (dot(a, b),)
        if mode == 'PROJECT':
            return scale(b, emit('div', dot(a, b), dot(b, b)))
        if mode == 'CROSS_PRODUCT':
            return tuple(emit('sub', emit('mul', a[i], b[j]), emit('mul', a[j], b[i]))
                         for i, j in ((1, 2), (2, 0), (0, 1)))
        if mode == 'FACEFORWARD':
            reverse = emit('le', zero, dot(lanes(2), b))
            return scale(a, emit('sub', literal(1), emit('mul', literal(2), reverse)))
        if mode in ('REFLECT', 'REFRACT'):
            normal = unit(b)
            cosine = dot(a, normal)
            if mode == 'REFLECT':
                return subtract(a, scale(normal, emit('mul', literal(2), cosine)))
            eta = channel(3)
            one = literal(1)
            sine2 = emit('sub', one, emit('mul', cosine, cosine))
            k = emit('sub', one, emit('mul', emit('mul', eta, eta), sine2))
            projection = emit('add', emit('mul', eta, cosine), emit('sqrt', emit('max', zero, k)))
            result = subtract(scale(a, eta), scale(normal, projection))
            return scale(result, emit('le', zero, k))
        c = lanes(2) if mode in ('WRAP', 'MULTIPLY_ADD') else (zero,)*3
        return tuple(scalar_math(*args) for args in zip(a, b, c))

    if kind == 'MATH':
        outputs = (scalar_math(*(channel(i) for i in range(3))),)
        record = Instruction('math', 'scalar', (0,1,2), (mode, limit))
    elif kind == 'VECT_MATH':
        outputs = vector_math()
    elif kind in ('COMBXYZ', 'COMBRGB'):
        outputs = tuple(channel(i) for i in range(3))
    elif kind in ('SEPXYZ', 'SEPRGB'):
        outputs = (channel(0, mode),)
    elif kind == 'INVERT':
        factor = channel(0)
        color = tuple(channel(1, i) for i in range(3))
        outputs = tuple(weighted(x, emit('sub', literal(1), x), factor) for x in color)
    elif kind == 'GAMMA':
        outputs = tuple(emit('gamma', channel(0, i), channel(1)) for i in range(3))
    elif kind == 'BRIGHTCONTRAST':
        scale = emit('add', literal(1), channel(2))
        offset = emit('sub', channel(1), emit('mul', literal(.5), channel(2)))
        outputs = tuple(emit('max', literal(0), emit('add', emit('mul', channel(0, i), scale), offset))
                        for i in range(3))
    elif kind == 'HUE_SAT':
        original = tuple(channel(4, i) for i in range(3))
        h, s, v = separate(*original)
        hue = emit('frac', emit('sub', emit('add', h, channel(0)), literal(.5)))
        adjusted = combine(hue, emit('mul', s, channel(1)), emit('mul', v, channel(2)))
        outputs = tuple(weighted(x, emit('max', literal(0), y), channel(3)) for x, y in zip(original, adjusted))
    elif kind == 'NORMAL':
        code.append(Instruction('authored', 'vector', payload=0))
        code.append(Instruction('normalize', 'vector', (0,)))
        if mode == 'Normal':
            outputs = tuple(range(2, 5))
            for lane in range(3):
                code.append(Instruction('component', 'float', (1,), lane))
        else:
            code.append(Instruction('input', 'vector', payload=0))
            code.append(Instruction('normalize', 'vector', (2,)))
            code.append(Instruction('dot', 'float', (1, 3)))
            outputs = (4,)
    elif kind == 'COMBINE_COLOR':
        outputs = combine(*(channel(i) for i in range(3)))
    elif kind == 'SEPARATE_COLOR':
        outputs = separate(*(channel(0, i) for i in range(3)))
    elif kind == 'MIX' and mode in ('UNIFORM', 'NON_UNIFORM'):
        varying = vector and mode == 'NON_UNIFORM'
        first = 4 if vector else 2
        def interpolate(lane):
            factor = channel(1, lane) if varying else channel(0)
            if clamp_factor:
                factor = clamp(factor, literal(0), literal(1))
            a, b = channel(first, lane), channel(first+1, lane)
            return weighted(a, b, factor)
        outputs = tuple(interpolate(i) for i in range(3)) if vector else (interpolate(None),)
        if not vector:
            record = Instruction('mix', 'scalar', (0,1,2), ('MIX', clamp_factor, False))
    elif kind in ('MIX', 'MIX_RGB'):
        outputs = mix_color()
        record = Instruction('mix', 'color', (2,0,1), (mode, clamp_factor, limit))
    elif kind == 'MAP_RANGE':
        outputs = tuple(map_range(i) for i in range(3)) if vector else (map_range(None),)
    elif kind == 'CLAMP':
        bound = ordered if mode == 'RANGE' else clamp
        outputs = (bound(channel(0), channel(1), channel(2)),)
    elif kind == 'RGBTOBW':
        r, g, b = (emit('mul', channel(0, i), literal(w)) for i, w in enumerate(scalar_weights('RGBA')))
        outputs = (emit('add', emit('add', r, g), b),)
    else:
        return None
    return Program(tuple(code), outputs, record)


def evaluate(node, graph, read, rounded=None, authored=None, *, arrays=None):
    """Emit straight-line Slang or fold the same instructions for constant sockets."""
    code, outputs = graph.code, graph.outputs
    values, lines = [], []
    for op, kind, args, payload in code:
        if op == 'math':
            operation, limit = payload
            operands = tuple(values[i] for i in args)
            if rounded:
                value = math_value(operation, *operands, rounded)
                if limit:
                    value = arrays.clip(value, 0., 1.) if arrays is not None else min(1., max(0., value))
                value = rounded(value)
            else:
                value = f'Math(MathOperation::{operation},{",".join(operands)},{str(limit).lower()})'
        elif op == 'authored':
            socket = node.outputs[payload]
            value = socket.default_value if rounded else authored(socket)
        elif op == 'normalize':
            v = values[args[0]]
            if rounded:
                length = math.hypot(*v)
                value = tuple(rounded(x / length) if length else 0. for x in v)
            else:
                value = f'v{len(values)}'
                lines.append(f'float3 {value}=dot({v},{v})>0.?normalize({v}):float3(0.);')
        elif op == 'dot':
            a, b = (values[i] for i in args)
            value = rounded(sum(x*y for x,y in zip(a,b))) if rounded else f'dot({a},{b})'
        elif op == 'input':
            socket = node.inputs[payload]
            expected = {'float': 'VALUE', 'vector': 'VECTOR', 'color': 'RGBA'}[kind]
            if socket.type != expected:
                raise TypeError(f'{node.name}.{socket.name}: expected {expected}, found {socket.type}')
            value = read(socket)
            if not rounded:
                name = f'arg{payload}'
                ty = 'float' if kind == 'float' else 'float3'
                lines.append(f'{ty} {name}={value};')
                value = name
        elif op == 'component':
            source = values[args[0]]
            if arrays is not None:
                # Each probe is a row. Scalar inputs broadcast over RGB.
                value = source[:, payload:payload+1] if arrays.ndim(source) == 2 and source.shape[1] == 3 else source
            else:
                value = source[payload] if rounded else f'{source}.{"xyz"[payload]}'
        elif op == 'constant':
            value = payload if rounded else str(payload)
        else:
            template, function = OPS[op]
            operands = [values[i] for i in args]
            if rounded:
                if arrays is not None and op in ('min', 'max'):
                    function = arrays.maximum if op == 'max' else arrays.minimum
                value = rounded(function(*operands))
            else:
                value = f'v{len(values)}'
                lines.append(f'{kind} {value}={template.format(*operands)};')
        values.append(value)
    result = tuple(values[i] for i in outputs)
    if arrays is not None and len(result) > 1:
        return arrays.column_stack(arrays.broadcast_arrays(*result))
    if rounded:
        return result[0] if len(result) == 1 else result
    expression = result[0] if len(result) == 1 else f'float3({",".join(result)})'
    return ''.join(lines) + f'return {expression};', len(result)
