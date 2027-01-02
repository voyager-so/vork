# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the flat, uncompressed scanlines requested from vork for Blender passes."""
import struct
import numpy as np

# Blender setting, pass name, component labels, socket type, session channel, EXR names
PASSES = (
    ('use_pass_mist', 'Mist', 'Z', 'VALUE', 'mist', ('Mist.Z',)),
    ('use_pass_z', 'Depth', 'Z', 'VALUE', 'depth', ('Z',)),
    ('use_pass_normal', 'Normal', 'XYZ', 'VECTOR', 'normal', tuple('Normal.'+c for c in 'XYZ')),
    ('use_pass_diffuse_color', 'DiffCol', 'RGB', 'COLOR', 'diffuse_color', tuple('diffuse_color.'+c for c in 'RGB')),
)


def requested(layer, scene=None):
    result = [entry for entry in PASSES if getattr(layer, entry[0])]
    comp = getattr(scene, 'compositing_node_group', None)
    if comp and scene.render.use_compositing and any(
            node.type == 'R_LAYERS' and node.layer == layer.name
            and any(out.name == 'Noisy Image' and out.is_linked for out in node.outputs)
            for node in comp.nodes):
        result.append((None, 'Noisy Image', 'RGBA', 'COLOR', 'noisy_image',
                       tuple('noisy_image.' + c for c in 'RGBA')))
    for domain in ('object', 'material', 'asset'):
        prop = 'use_pass_cryptomatte_'+domain
        if not getattr(layer, prop):
            continue
        for index in range(layer.pass_cryptomatte_depth//2):
            label = f'Crypto{domain.title()}{index:02d}'
            result.append((prop, label, 'RGBA', 'COLOR', 'crypto_'+domain,
                           tuple(label+'.'+c for c in 'RGBA')))
    return result


def matte_key(name):
    """Cryptomatte specifies the first seven hex digits of MurmurHash3 x86-32."""
    def rotate(value, bits):
        return ((value << bits) | (value >> (32-bits))) & 0xffffffff

    data = name.encode()
    h = 0
    for offset in range(0, len(data), 4):
        block = data[offset:offset+4]
        k = int.from_bytes(block, 'little') * 0xcc9e2d51 & 0xffffffff
        h ^= rotate(k, 15) * 0x1b873593 & 0xffffffff
        if len(block) == 4:
            h = (rotate(h, 13) * 5 + 0xe6546b64) & 0xffffffff
    h ^= len(data)
    h = (h ^ (h >> 16)) * 0x85ebca6b & 0xffffffff
    h = (h ^ (h >> 13)) * 0xc2b2ae35 & 0xffffffff
    return f'{h ^ (h >> 16):08x}'[:7]


def read(path, size, passes, result=None, layer_name=''):
    width, height = size
    with path.open('rb') as stream:
        def string():
            value = bytearray()
            for _ in range(256):
                char = stream.read(1)
                if char == b'\0':
                    return value.decode()
                if not char:
                    break
                value.extend(char)
            raise ValueError('Invalid EXR header string')

        if stream.read(8) != struct.pack('<II', 20000630, 2):
            raise ValueError('Expected a single-part scanline EXR')
        header = {}
        while name := string():
            string()  # Attribute type
            length, = struct.unpack('<I', stream.read(4))
            if length > 16*1024*1024:
                raise ValueError('EXR attribute exceeds 16 MiB')
            header[name] = stream.read(length)
        if (header['compression'] != b'\0' or
                header['dataWindow'] != struct.pack('<4i', 0, 0, width-1, height-1)):
            raise ValueError('Unexpected vork EXR resolution or compression')
        if result is not None:
            for key, value in header.items():
                if key.startswith('cryptomatte/') and key.endswith('/name'):
                    # Blender adds the view layer to each pass when writing EXR.
                    source = key[:-4]
                    name = layer_name+'.'+value.decode()
                    target = 'cryptomatte/'+matte_key(name)+'/'
                    result.stamp_data_add_field(target+'name', name)
                    for field in ('hash', 'conversion', 'manifest'):
                        result.stamp_data_add_field(target+field, header[source+field].decode())
        channels = header['channels']
        layout = [('row', '<i4'), ('bytes', '<u4')]
        while channels != b'\0':
            name, desc = channels.split(b'\0', 1)
            kind, xs, ys = struct.unpack_from('<i4xii', desc)
            if xs != 1 or ys != 1 or kind not in (1, 2):
                raise ValueError('Expected full-resolution floating point channels')
            layout.append((name.decode(), '<f2' if kind == 1 else '<f4', width))
            channels = desc[16:]
        offsets = np.fromfile(stream, dtype='<u8', count=height)
        dtype = np.dtype(layout)
        if not np.array_equal(offsets, stream.tell() + np.arange(height)*dtype.itemsize):
            raise ValueError('Expected contiguous EXR scanlines')
        rows = np.fromfile(stream, dtype=dtype, count=height)
        if (len(rows) != height or not np.array_equal(rows['row'], np.arange(height))
                or np.any(rows['bytes'] != dtype.itemsize-8)):
            raise ValueError('Incomplete EXR scanlines. Check available disk space.')
    for name, fields in [('Combined', 'RGBA')] + [(p[1], p[-1]) for p in passes]:
        values = np.stack([rows[f][::-1] for f in fields], axis=-1, dtype=np.float32)
        if name == 'Normal':
            # Inverse of pose.basis_matrix, from vork world axes to Blender world axes.
            values = values[..., [0, 2, 1]]
            values[..., 1] *= -1
        yield name, np.ascontiguousarray(values)
