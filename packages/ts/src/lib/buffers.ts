import { Buffer } from 'node:buffer';
import { createHash } from 'node:crypto';
import type { Scene } from '../schema.js';
import { BINARY_BUFFER_MIN_BYTES } from './constants.js';

type SceneBuffer = NonNullable<Scene['buffers']>[string];
type Scalar = 'f32' | 'i32' | 'u32';
type Layout = readonly [number, Scalar];
type PackedIndex = Map<string, [DataView, number]>;

/** Visit each buffer once, including inline buffers in nested nodes. */
export function* bufferObjects(scene: unknown): Generator<[string, SceneBuffer]> {
  for (const [path, value] of _visit_buffers(scene, 'scene', _new_seen())) {
    yield [path, value as SceneBuffer];
  }
}

/** Externalize large inline buffers on the writer's clone. */
export function externalBuffers(scene: Scene, file: string): Uint8Array | undefined {
  return _external_buffers(scene, file) ?? undefined;
}

const _is_array = Array.isArray as (value: unknown) => value is unknown[];
const _is_integer = Number.isInteger as (value: unknown) => value is number;
const _is_dimension = _is_integer;
const _is_finite_number = Number.isFinite as (value: unknown) => value is number;
const _is_string = (value: unknown): value is string => typeof value === 'string';
const len = (value: unknown[] | DataView): number => Array.isArray(value) ? value.length : value.byteLength;
const str = String;

function _field(value: object, key: string): unknown {
  return (value as Record<string, unknown>)[key];
}

function _layout(kind: unknown): Layout | null {
  if (typeof kind === 'string' && Object.hasOwn(_BUF_TYPES, kind)) {
    return _BUF_TYPES[kind as keyof typeof _BUF_TYPES];
  }
  return null;
}

function _first_visit(value: unknown, seen: WeakSet<object>): value is object {
  if (typeof value !== 'object' || value === null || seen.has(value)) return false;
  seen.add(value);
  return true;
}

function* _children(value: object, path: string): Generator<[string, unknown]> {
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index++) {
      yield [`${path}[${index}]`, value[index]];
    }
  } else {
    for (const [key, child] of Object.entries(value)) {
      yield [`${path}.${key}`, child];
    }
  }
}

function _buffer_error(name: string, message: string): RangeError {
  return new RangeError(`buffer ${name}: ${message}`);
}

function _pack_scalar(packed: DataView, at: number, scalar: Scalar, value: number, name: string): void {
  switch (scalar) {
    case 'f32': {
      const rounded = Math.fround(value);
      if (!Number.isFinite(rounded)) throw _buffer_error(name, 'expected finite f32');
      packed.setFloat32(at, rounded, _LITTLE_ENDIAN);
      break;
    }
    case 'i32':
      packed.setInt32(at, value, _LITTLE_ENDIAN);
      break;
    case 'u32':
      packed.setUint32(at, value, _LITTLE_ENDIAN);
      break;
  }
}

const _allocate = (size: number) => new DataView(new ArrayBuffer(size));
const _bytes = (packed: DataView) => Buffer.from(packed.buffer, packed.byteOffset, packed.byteLength);
const _new_seen = () => new WeakSet<object>();
const _new_parts = (): DataView[] => [];
const _new_packed_index = (): PackedIndex => new Map();
const _lookup_bytes = (shared: PackedIndex, key: string) => shared.get(key);
const _equal_bytes = (first: DataView, second: DataView): boolean => _bytes(first).equals(_bytes(second));
const _push_bytes = (parts: DataView[], packed: DataView): void => { parts.push(packed); };

function _hash_bytes(packed: DataView): string {
  return createHash('sha256').update(_bytes(packed)).digest('hex');
}

function _index_bytes(shared: PackedIndex, key: string, packed: DataView, offset: number): void {
  shared.set(key, [packed, offset]);
}

function _set_sidecar(buffer: object, file: string, offset: number, count: number): void {
  Reflect.deleteProperty(buffer, 'data');
  Object.assign(buffer, {file, offset, count});
}

function _join_bytes(parts: DataView[], offset: number): Buffer | null {
  return offset ? Buffer.concat(parts.map(_bytes), offset) : null;
}

// Generate from packages/python/vork/__init__.py with:
// PYTHONPATH=packages/python python3 -c "from vork import _generate_ts_buffer_writer as generate; generate('packages/ts/src/lib/buffers.ts')"
// Pass check=True to verify the generated code instead of rewriting it.
// BEGIN GENERATED BUFFER CONTRACT
const _SCALAR_BYTES = 4;
const _LITTLE_ENDIAN = true;
const _DIMENSIONS = 3;
const _BUF_TYPES = {
  f32: [1, "f32"],
  i32: [1, "i32"],
  u32: [1, "u32"],
  vec2: [2, "f32"],
  vec3: [3, "f32"],
  vec4: [4, "f32"],
  uvec4: [4, "u32"],
  mat4: [16, "f32"],
} as const;
const _INT_RANGES = {
  i32: [-2147483648, 2147483647],
  u32: [0, 4294967295],
} as const;

function* _visit_buffers(value: unknown, path: string, seen: WeakSet<object>): Generator<[string, object, Layout]> {
  if (!_first_visit(value, seen)) {
    return;
  }
  const layout = _layout(_field(value, "type"));
  if (layout != null) {
    if (_is_array(_field(value, "data")) || _is_string(_field(value, "file"))) {
      yield [path, value, layout];
      return;
    }
  }
  for (const [child_path, child] of _children(value, path)) {
    yield* _visit_buffers(child, child_path, seen);
  }
}

function _pack_row(packed: DataView, at: number, end: number, layout: Layout, row: unknown, name: string): number {
  if (_is_array(row)) {
    const start = at;
    for (const value of row) {
      at += _pack_row(packed, at, end, layout, value, name);
    }
    return (at - start);
  }
  const [width, scalar] = layout;
  if (at >= end) {
    throw _buffer_error(name, ("element width must be " + str(width)));
  }
  if (!_is_finite_number(row)) {
    throw _buffer_error(name, "expected finite numbers");
  }
  if (scalar !== "f32") {
    const [minimum, maximum] = _INT_RANGES[scalar];
    if (!_is_integer(row) || row < minimum || row > maximum) {
      throw _buffer_error(name, ("expected " + scalar));
    }
  }
  _pack_scalar(packed, at, scalar, row, name);
  return _SCALAR_BYTES;
}

function _pack_buffer(name: string, buffer: object, layout: Layout): [DataView, number] | null {
  const data = _field(buffer, "data");
  if (!_is_array(data)) {
    return null;
  }
  const width = layout[0];
  const count = len(data);
  const stride = (width * _SCALAR_BYTES);
  const size = (count * stride);
  if (size < BINARY_BUFFER_MIN_BYTES) {
    return null;
  }
  if (count > _INT_RANGES["u32"][1]) {
    throw _buffer_error(name, "element count must fit u32");
  }
  const offset = _field(buffer, "offset");
  if (_field(buffer, "file") != null || _field(buffer, "count") != null || (offset != null && (!_is_integer(offset) || offset !== 0))) {
    throw _buffer_error(name, "inline data cannot have file, offset or count");
  }
  const dims = _field(buffer, "dims");
  if (dims != null) {
    if (!_is_array(dims) || len(dims) !== _DIMENSIONS) {
      throw _buffer_error(name, "data length must match positive dims product");
    }
    let product = 1;
    for (const dim of dims) {
      if (!_is_dimension(dim) || dim <= 0 || dim > _INT_RANGES["u32"][1]) {
        throw _buffer_error(name, "data length must match positive dims product");
      }
      product *= dim;
    }
    if (product !== count) {
      throw _buffer_error(name, "data length must match positive dims product");
    }
  }
  const packed = _allocate(size);
  let at = 0;
  for (const row of data) {
    if (_pack_row(packed, at, (at + stride), layout, row, name) !== stride) {
      throw _buffer_error(name, ("element width must be " + str(width)));
    }
    at += stride;
  }
  return [packed, count];
}

function _external_buffers(scene: Scene, file: string): Buffer | null {
  const parts = _new_parts();
  let offset = 0;
  const shared = _new_packed_index();
  for (const [name, buffer, layout] of _visit_buffers(scene, "scene", _new_seen())) {
    const result = _pack_buffer(name, buffer, layout);
    if (result == null) {
      continue;
    }
    const [packed, count] = result;
    const key = _hash_bytes(packed);
    const previous = _lookup_bytes(shared, key);
    if (previous != null && _equal_bytes(previous[0], packed)) {
      _set_sidecar(buffer, file, previous[1], count);
    } else {
      _set_sidecar(buffer, file, offset, count);
      _index_bytes(shared, key, packed, offset);
      _push_bytes(parts, packed);
      offset += len(packed);
    }
  }
  return _join_bytes(parts, offset);
}
