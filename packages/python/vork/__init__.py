"""Scene input types, the shared vork standard library, scene writing and rendering."""
from ._call_keys import CALL_KEYS as _CALL_KEYS
import copy
import hashlib
import json
import math
import os
from ._engine import run_engine as _run_engine
import struct
import stat
import tempfile
import uuid
import re
from typing import Any, Optional, Sequence, Union, TypedDict
from .types import Scene
from ._validate import helper_options as _helper_options
from .session import Session, SessionError
from .ask import ask

# SDK authoring choice: externalize buffers of at least 4 KiB.
BINARY_BUFFER_MIN_BYTES = 4096


def _identity(path: str) -> str:
    """The physical path, resolving the nearest existing ancestor of a missing file."""
    try:
        return os.path.realpath(path, strict=True)
    except FileNotFoundError:
        parent = os.path.dirname(path)
        return path if parent == path else os.path.join(_identity(parent), os.path.basename(path))


def _scene_buffers(value):
    """Visit each buffer object once, preserving shared references."""
    for path, buffer, _ in _visit_buffers(value, 'scene', set()):
        yield path, buffer


def _is_array(value):
    return isinstance(value, (list, tuple))


def _is_string(value):
    return isinstance(value, str)


def _is_integer(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and (
        isinstance(value, int) or value.is_integer()
    )


def _is_dimension(value):
    return type(value) is int


def _is_finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and (isinstance(value, int) or math.isfinite(value)))


def _field(value, key):
    return value.get(key) if isinstance(value, dict) else None


def _layout(kind):
    return _BUF_TYPES.get(kind) if isinstance(kind, str) else None


def _first_visit(value, seen):
    if not isinstance(value, (dict, list, tuple)) or id(value) in seen:
        return False
    seen.add(id(value))
    return True


def _children(value, path):
    if isinstance(value, dict):
        for key, child in value.items():
            yield f'{path}.{key}', child
    else:
        for index, child in enumerate(value):
            yield f'{path}[{index}]', child


def _buffer_error(name, message):
    return ValueError(f'buffer {name}: {message}')


def _pack_scalar(packed, at, scalar, value, name):
    try:
        _SCALAR_PACKERS[scalar].pack_into(packed, at, value if scalar == 'f32' else int(value))
    except (struct.error, OverflowError):
        expected = 'finite f32' if scalar == 'f32' else scalar
        raise _buffer_error(name, 'expected ' + expected) from None


_allocate = bytearray
_new_seen = set
_new_parts = list
_new_packed_index = dict
_lookup_bytes = dict.get
_equal_bytes = bytearray.__eq__
_push_bytes = list.append


def _hash_bytes(packed):
    return hashlib.sha256(packed).digest()


def _index_bytes(shared, key, packed, offset):
    shared[key] = packed, offset


def _set_sidecar(buffer, file, offset, count):
    del buffer['data']
    buffer.update(file=file, offset=offset, count=count)


def _join_bytes(parts, offset):
    return b''.join(parts) if offset else None


# The TypeScript writer is generated from this buffer contract.
_SCALAR_BYTES = 4
_LITTLE_ENDIAN = True
_DIMENSIONS = 3
_BUF_TYPES = {
    'f32': (1, 'f32'),
    'i32': (1, 'i32'),
    'u32': (1, 'u32'),
    'vec2': (2, 'f32'),
    'vec3': (3, 'f32'),
    'vec4': (4, 'f32'),
    'ivec2': (2, 'i32'),
    'ivec3': (3, 'i32'),
    'ivec4': (4, 'i32'),
    'uvec2': (2, 'u32'),
    'uvec3': (3, 'u32'),
    'uvec4': (4, 'u32'),
    'mat4': (16, 'f32'),
}
_INT_RANGES = {
    'i32': (-2147483648, 2147483647),
    'u32': (0, 4294967295),
}
_SCALAR_PACKERS = {
    scalar: struct.Struct(('<' if _LITTLE_ENDIAN else '>') + code)
    for scalar, code in {'f32': 'f', 'i32': 'i', 'u32': 'I'}.items()
}


def _visit_buffers(value, path, seen):
    if not _first_visit(value, seen):
        return
    layout = _layout(_field(value, 'type'))
    if layout is not None:
        if _is_array(_field(value, 'data')) or _is_string(_field(value, 'file')):
            yield (path, value, layout)
            return
    for child_path, child in _children(value, path):
        yield from _visit_buffers(child, child_path, seen)


def _pack_row(packed, at, end, layout, row, name):
    if _is_array(row):
        start = at
        for value in row:
            at += _pack_row(packed, at, end, layout, value, name)
        return at - start
    width, scalar = layout
    if at >= end:
        raise _buffer_error(name, 'element width must be ' + str(width))
    if not _is_finite_number(row):
        raise _buffer_error(name, 'expected finite numbers')
    if scalar != 'f32':
        minimum, maximum = _INT_RANGES[scalar]
        if not _is_integer(row) or row < minimum or row > maximum:
            raise _buffer_error(name, 'expected ' + scalar)
    _pack_scalar(packed, at, scalar, row, name)
    return _SCALAR_BYTES


def _pack_buffer(name, buffer, layout):
    data = _field(buffer, 'data')
    if not _is_array(data):
        return None
    width = layout[0]
    count = len(data)
    stride = width * _SCALAR_BYTES
    size = count * stride
    if size < BINARY_BUFFER_MIN_BYTES:
        return None
    if count > _INT_RANGES['u32'][1]:
        raise _buffer_error(name, 'element count must fit u32')
    offset = _field(buffer, 'offset')
    if _field(buffer, 'file') is not None or _field(buffer, 'count') is not None or (
        offset is not None and (not _is_integer(offset) or offset != 0)
    ):
        raise _buffer_error(name, 'inline data cannot have file, offset or count')

    dims = _field(buffer, 'dims')
    if dims is not None:
        if not _is_array(dims) or len(dims) != _DIMENSIONS:
            raise _buffer_error(name, 'data length must match positive dims product')
        product = 1
        for dim in dims:
            if not _is_dimension(dim) or dim <= 0 or dim > _INT_RANGES['u32'][1]:
                raise _buffer_error(name, 'data length must match positive dims product')
            product *= dim
        if product != count:
            raise _buffer_error(name, 'data length must match positive dims product')

    packed = _allocate(size)
    at = 0
    for row in data:
        if _pack_row(packed, at, at + stride, layout, row, name) != stride:
            raise _buffer_error(name, 'element width must be ' + str(width))
        at += stride
    return (packed, count)


def _external_buffers(scene, file):
    parts = _new_parts()
    offset = 0
    shared = _new_packed_index()
    for name, buffer, layout in _visit_buffers(scene, 'scene', _new_seen()):
        result = _pack_buffer(name, buffer, layout)
        if result is None:
            continue
        packed, count = result
        key = _hash_bytes(packed)
        previous = _lookup_bytes(shared, key)
        if previous is not None and _equal_bytes(previous[0], packed):
            _set_sidecar(buffer, file, previous[1], count)
        else:
            _set_sidecar(buffer, file, offset, count)
            _index_bytes(shared, key, packed, offset)
            _push_bytes(parts, packed)
            offset += len(packed)
    return _join_bytes(parts, offset)


def _generate_ts_buffer_writer(path, *, check=False):
    """Emit the buffer contract as TypeScript using its small, explicit syntax subset."""
    import ast
    import inspect
    from pathlib import Path

    signatures = {
        _visit_buffers: '*(value: unknown, path: string, seen: WeakSet<object>): Generator<[string, object, Layout]>',
        _pack_row: '(packed: DataView, at: number, end: number, layout: Layout, row: unknown, name: string): number',
        _pack_buffer: '(name: string, buffer: object, layout: Layout): [DataView, number] | null',
        _external_buffers: '(scene: Scene, file: string): Buffer | null',
    }
    operators = {
        ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Or: '||', ast.And: '&&',
        ast.Eq: '===', ast.NotEq: '!==',
        ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=',
    }

    def expr(node):
        match node:
            case ast.Constant(value=value):
                return json.dumps(value)
            case ast.Name(id=name):
                return name
            case ast.BinOp(left=left, op=op, right=right):
                return f'({expr(left)} {operators[type(op)]} {expr(right)})'
            case ast.BoolOp(op=op, values=values):
                return '(' + f' {operators[type(op)]} '.join(map(expr, values)) + ')'
            case ast.Compare(left=left, ops=[ast.Is()], comparators=[ast.Constant(value=None)]):
                return f'{expr(left)} == null'
            case ast.Compare(left=left, ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]):
                return f'{expr(left)} != null'
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                return f'{expr(left)} {operators[type(op)]} {expr(right)}'
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return f'!{expr(operand)}'
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
                return f'{name}(' + ', '.join(map(expr, args)) + ')'
            case ast.Tuple(elts=items):
                return '[' + ', '.join(map(expr, items)) + ']'
            case ast.Subscript(value=value, slice=index):
                return f'{expr(value)}[{expr(index)}]'
            case ast.Yield(value=value):
                return f'yield {expr(value)}'
            case ast.YieldFrom(value=value):
                return f'yield* {expr(value)}'
        raise ValueError(f'Unsupported buffer contract expression: {ast.dump(node)}')

    def block(statements, mutable, indent=1):
        prefix = '  ' * indent

        def nested(statements):
            return block(statements, mutable, indent + 1)

        for node in statements:
            match node:
                case ast.Assign(targets=[target], value=value):
                    declaration = 'let' if isinstance(target, ast.Name) and target.id in mutable else 'const'
                    yield f'{prefix}{declaration} {expr(target)} = {expr(value)};'
                case ast.AugAssign(target=target, op=op, value=value):
                    yield f'{prefix}{expr(target)} {operators[type(op)]}= {expr(value)};'
                case ast.If(test=test, body=body, orelse=otherwise):
                    condition = expr(test)
                    if not isinstance(test, ast.BoolOp):
                        condition = f'({condition})'
                    yield f'{prefix}if {condition} {{'
                    yield from nested(body)
                    if otherwise:
                        yield f'{prefix}}} else {{'
                        yield from nested(otherwise)
                    yield f'{prefix}}}'
                case ast.For(target=target, iter=items, body=body, orelse=[]):
                    yield f'{prefix}for (const {expr(target)} of {expr(items)}) {{'
                    yield from nested(body)
                    yield f'{prefix}}}'
                case ast.Return(value=value):
                    yield f'{prefix}return{(" " + expr(value)) if value else ""};'
                case ast.Raise(exc=error, cause=None):
                    yield f'{prefix}throw {expr(error)};'
                case ast.Continue():
                    yield f'{prefix}continue;'
                case ast.Expr(value=value):
                    yield f'{prefix}{expr(value)};'
                case _:
                    raise ValueError(f'Unsupported buffer contract statement: {ast.dump(node)}')

    path = Path(path)
    constants = path.with_name('constants.ts').read_text(encoding='utf-8')
    threshold = re.search(r'^export const BINARY_BUFFER_MIN_BYTES = (\d+);$', constants, re.MULTILINE)
    if threshold is None or int(threshold[1]) != BINARY_BUFFER_MIN_BYTES:
        raise ValueError('The SDK binary buffer thresholds must match')

    def table(name, entries):
        return [f'const {name} = {{',
                *(f'  {key}: {json.dumps(value)},' for key, value in entries.items()),
                '} as const;']

    lines = [
        'const _SCALAR_BYTES = ' + str(_SCALAR_BYTES) + ';',
        'const _LITTLE_ENDIAN = ' + json.dumps(_LITTLE_ENDIAN) + ';',
        'const _DIMENSIONS = ' + str(_DIMENSIONS) + ';',
        *table('_BUF_TYPES', _BUF_TYPES),
        *table('_INT_RANGES', _INT_RANGES),
    ]
    for function, signature in signatures.items():
        tree = ast.parse(inspect.getsource(function)).body[0]
        mutable = {node.target.id for node in ast.walk(tree)
                   if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)}
        star = '*' if signature.startswith('*') else ''
        lines.extend(['', f'function{star} {function.__name__}{signature.removeprefix("*")} {{',
                      *block(tree.body, mutable), '}'])
    source = path.read_text(encoding='utf-8')
    marker = '// BEGIN GENERATED BUFFER CONTRACT\n'
    prefix, _ = source.split(marker, 1)
    generated = prefix + marker + '\n'.join(lines) + '\n'
    if check:
        if source != generated:
            raise ValueError(f'{path} has a stale generated buffer contract')
    else:
        path.write_text(generated, encoding='utf-8')


def _previous_sidecars(path):
    try:
        with open(path, encoding='utf-8') as f:
            previous = json.load(f)
    except (FileNotFoundError, ValueError):
        return set()
    pattern = re.escape(os.path.basename(path)) + r'\.buffers\.[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.bin'
    return {os.path.join(os.path.dirname(path), buffer['file']) for _, buffer in _scene_buffers(previous)
            if isinstance(buffer.get('file'), str) and re.fullmatch(pattern, buffer['file'])}


def write_scene(scene: Scene, path: str, base_dir: Optional[str] = None) -> str:
    """Write scene JSON with relative resource paths and a binary sidecar for large buffers.

    Mirrors writeScene in @voyager-so/vork: resource paths resolve against base_dir (default:
    the working directory) and are written relative to the scene's directory; inline buffers
    of at least 4 KiB go to an immutable PATH.buffers.UUID.bin sidecar. The JSON is
    atomically replaced after its sidecar is complete; obsolete owned sidecars are removed. The input is not
    modified. Serialize saves and buffer reads at one destination; copy JSON and
    its resources for a lasting snapshot. Returns the absolute scene path.
    """
    destination = os.path.abspath(path)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    if os.path.islink(destination):
        raise ValueError('write_scene destination must not be a symbolic link')
    scene_dir = os.path.realpath(os.path.dirname(destination))
    physical = os.path.join(scene_dir, os.path.basename(destination))
    base = os.path.abspath(base_dir if base_dir is not None else os.getcwd())

    def asset_path(file: str) -> str:
        source = os.path.join(base, file)
        physical_source = os.path.join(_identity(os.path.dirname(source)), os.path.basename(source))
        try:
            return os.path.relpath(physical_source, scene_dir)
        except ValueError:  # another Windows drive: keep it absolute, as Node's path.relative does
            return physical_source

    result = copy.deepcopy(scene)

    # Generated from the Rust scene schema, shared with the TypeScript writer.
    from importlib.resources import files
    graph = json.loads(files(__package__).joinpath('_resource_slots.json').read_text())
    from ._files import resource_slots
    slots = resource_slots(result, graph)
    for parent, key in slots:
        parent[key] = asset_path(parent[key])
    previous = _previous_sidecars(physical)
    # Publish a complete pair before retiring obsolete generated siblings.
    binary_path = f'{physical}.buffers.{uuid.uuid4()}.bin'
    binary = _external_buffers(result, os.path.relpath(binary_path, scene_dir))
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    temporary = None
    binary_created = False
    temporary_created = False
    try:
        if binary is not None:
            handle = os.open(binary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            binary_created = True
            with os.fdopen(handle, 'wb') as f:
                f.write(binary)
        temporary = f'{physical}.{uuid.uuid4()}.tmp'
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        temporary_created = True
        with os.fdopen(handle, 'wb') as f:
            f.write(text.encode('utf-8'))
        try:
            existing = os.lstat(physical)
        except FileNotFoundError:
            existing = None
        if existing is not None and stat.S_ISREG(existing.st_mode):
            os.chmod(temporary, stat.S_IMODE(existing.st_mode))
        # Creation respects umask; replacement JSON preserves its existing mode.
        os.replace(temporary, physical)
    except BaseException:
        if temporary_created and os.path.exists(temporary):
            os.unlink(temporary)
        if binary_created:
            os.unlink(binary_path)
        raise
    retained = {os.path.realpath(os.path.join(scene_dir, parent[key])) for parent, key in slots}
    for old in previous:
        if os.path.realpath(old) not in retained:
            try:
                if stat.S_ISREG(os.lstat(old).st_mode):
                    os.unlink(old)
            except FileNotFoundError:
                pass
    return destination


def std(function: str, argument: Any = None, **options: Any) -> Any:
    """Evaluate a shared std helper; pass either a JSON argument or keyword options.

    VORK_BIN selects the executable. Failures raise RuntimeError carrying the CLI's message.
    """
    if argument is not None and options:
        raise TypeError('pass an argument or keyword options')
    result = _run_engine(
        ['std', function, '-'],
        input=json.dumps(options if argument is None else argument, allow_nan=False),
        text=True, capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f'vork std {function}: {result.stderr.strip() or f"exit {result.returncode}"}')
    return json.loads(result.stdout)


@_helper_options
def _render_arguments(scene: str, out: Union[str, dict, Sequence[Union[str, dict]]], *, at: Optional[float] = None,
                     frame_start: Optional[int] = None, frame_end: Optional[int] = None,
                     profile: Optional[str] = None, camera_memory_mib: Optional[int] = None,
                     set: Optional[dict] = None,
                     channels: Optional[Sequence[str]] = None) -> list:
    """The `vork render` command line; channels default to color, ["all"] selects all.

    set accepts resolution, fps, seed, samples, denoise and camera.
    """
    args = ['render', str(scene)]
    for path in [out] if isinstance(out, (str, dict)) else out:
        args += ['--out', json.dumps(path, allow_nan=False, separators=(',', ':')) if isinstance(path, dict) else str(path)]
    if at is not None:
        args += ['--at', str(at)]
    if frame_start is not None:
        args += ['--frame-start', str(frame_start)]
    if frame_end is not None:
        args += ['--frame-end', str(frame_end)]
    if profile is not None:
        args += ['--profile', str(profile)]
    if camera_memory_mib is not None:
        args += ['--camera-memory-mib', str(camera_memory_mib)]
    for key, value in (set or {}).items():
        if key not in _CALL_KEYS:
            raise TypeError('unknown render-call field: ' + key)
        args += ['--set', key + '=' + json.dumps(value, allow_nan=False, separators=(',', ':'))]
    if channels:
        args += ['--channels', ','.join(channels)]
    return args


class ExposureSummary(TypedDict):
    frames: int
    coverage: float
    clipped: Optional[float]
    near_black: Optional[float]
    mean: Optional[float]
    worst_clipped: Optional[dict[str, Union[float, int]]]
    worst_near_black: Optional[dict[str, Union[float, int]]]


class ExposureOutput(TypedDict):
    output: str
    exposure: ExposureSummary


class RenderWarning(TypedDict):
    code: str
    requested: dict[str, Any]
    dropped: str


class RenderResult(TypedDict):
    warnings: list[RenderWarning]
    exposure: list[ExposureOutput]


def _completion_record(output: str, frame_start: Optional[int], frame_end: Optional[int]) -> str:
    """The meta.json a finished render of `output` wrote (vork help outputs, Sidecars)."""
    directory = output.endswith(os.sep) or output.endswith('/')
    extension = os.path.splitext(output)[1].lower()
    file = not directory and extension in ('.png', '.mp4', '.mov', '.wav', '.exr')
    name = os.path.basename(output)
    folder = os.path.dirname(output) if file else output
    if (not file or extension == '.exr') and (frame_start is not None or frame_end is not None):
        # A range of a sequence is a chunk: FIRST-LAST takes the frame number's place.
        parts = (name + '.meta.json' if file else '%06d.meta.json').split('%06d')
        first = f'{frame_start or 0:06d}'
        if frame_end is not None:
            return os.path.join(folder, f'{first}-{frame_end:06d}'.join(parts))
        # The chunk ran to the clip's end and cleared every other record starting at FIRST.
        pattern = re.escape(parts[0]) + re.escape(first) + r'-(\d{6,})' + ''.join(
            fr'{re.escape(first)}-\1' + re.escape(part) if i else re.escape(part) for i, part in enumerate(parts[1:]))
        records = [entry for entry in os.listdir(folder or '.') if re.fullmatch(pattern, entry)]
        if len(records) > 1:
            # A whole export of a different EXR pattern can look like a chunk.
            # The writer records the native destination and selection beside it.
            def belongs(entry: str) -> bool:
                key = hashlib.sha256(os.fsencode(entry)).hexdigest()
                last = int(re.fullmatch(pattern, entry).group(1))
                identity = b'vork output record 1\0' + (os.fsencode(name) if file else b'') + b'\0'
                if last > 0xffffffff:
                    return False
                try:
                    with open(os.path.join(folder, '.vork-record-' + key), 'rb') as marker:
                        return marker.read() == identity + struct.pack('<II', frame_start or 0, last)
                except FileNotFoundError:
                    return False
            records = [entry for entry in records if belongs(entry)]
        [record] = records
        return os.path.join(folder, record)
    if '%06d' in name:
        before, after = name.split('%06d', 1)
        name = before.rstrip('._-') + after
    sidecar = 'meta.json' if name.startswith('.') and '.' not in name[1:] else name + '.meta.json'
    return os.path.join(folder, sidecar) if file else os.path.join(output, 'meta.json')


def render(scene: str, out: Union[str, dict, Sequence[Union[str, dict]]], **options: Any) -> RenderResult:
    """Render, print the CLI exposure report, and return full-precision statistics per output.

    Options are render-time choices (at, frame_start, frame_end, profile,
    camera_memory_mib, set, channels). EXR and control-only outputs have no exposure entry.
    VORK_BIN selects the executable; the scene file is unchanged.
    """
    _run_engine(_render_arguments(scene, out, **options),
                   check=True)
    exposure = []
    warnings = []
    for output in [out] if isinstance(out, (str, dict)) else out:
        output = output["file"] if isinstance(output, dict) else output
        path = _completion_record(output, options.get('frame_start'), options.get('frame_end'))
        with open(path, encoding='utf-8') as f:
            metadata = json.load(f)
        for warning in metadata['warnings']:
            if warning not in warnings:
                warnings.append(warning)
        if metadata.get('exposure') is not None:
            exposure.append({'output': output, 'exposure': metadata['exposure']})
    return {'exposure': exposure, 'warnings': warnings}


@_helper_options
def environment_image(file: str, output: str, *, name: str = 'environment', threshold: float = 10,
                      color_space: Optional[str] = None, fps: float = 24,
                      scene_dir: Optional[str] = None) -> dict:
    """Preprocess HDR lighting. Image references are relative to scene_dir or the working directory."""
    options = dict(file=file, output=output, name=name, threshold=threshold, fps=fps)
    if color_space is not None:
        options['color_space'] = color_space
    if scene_dir is not None:
        options['scene_dir'] = scene_dir
    return std('environment', options)


@_helper_options
def sky(*, name: str = 'sky', sun_elevation: float = 0.261799, sun_rotation: float = 0,
        altitude: float = 100, air_density: float = 1, aerosol_density: float = 1,
        ozone_density: float = 1, sun_size: float = 0.00951204, sun_intensity: float = 1) -> dict:
    """Nishita atmosphere and an ordinary solar emitter."""
    return std('sky', dict(name=name, sun_elevation=sun_elevation, sun_rotation=sun_rotation,
                          altitude=altitude, air_density=air_density, aerosol_density=aerosol_density,
                          ozone_density=ozone_density, sun_size=sun_size, sun_intensity=sun_intensity))


def export_asset(scene: str, out: str, *, root: Optional[str] = None,
                 at: Optional[Union[float, str]] = None,
                 frame_start: Optional[int] = None, frame_end: Optional[int] = None,
                 allow_losses: Optional[Sequence[str]] = None) -> dict:
    """Export an evaluated glTF/GLB snapshot or frame-range clip and return NAME.export.json.

    Each allowed loss names one diagnostic code; unsupported stages still fail.
    """
    args = ['export', str(scene), '--out', str(out)]
    if root is not None:
        args += ['--root', root]
    if at is not None:
        args += ['--at', str(at)]
    if frame_start is not None:
        args += ['--frame-start', str(frame_start)]
    if frame_end is not None:
        args += ['--frame-end', str(frame_end)]
    for code in allow_losses or []:
        args += ['--allow-loss', code]
    _run_engine(args, check=True)
    with open(os.path.splitext(out)[0] + '.export.json', encoding='utf-8') as file:
        return json.load(file)


def publish_take(scene: str, output: str) -> str:
    """Publish the scene's simulated outputs and return the immutable generation."""
    result = _run_engine(['take', 'publish', str(scene), '--output', str(output)],
                         check=True, stdout=-1, text=True)
    return json.loads(result.stdout)['generation']


def export_take(take: str, output: str) -> None:
    """Export the take to a new directory of Alembic and OpenVDB files."""
    _run_engine(['take', 'export', str(take), '--output', str(output)], check=True)
from . import geo, sim
