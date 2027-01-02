# SPDX-License-Identifier: GPL-3.0-or-later
"""Write material graph programs and image inputs without changing source data."""
import errno
from pathlib import Path
from collections import OrderedDict
from tempfile import NamedTemporaryFile
from hashlib import blake2b

import bpy

from .openpbr import translate as translate_openpbr
from .materials import Compiler, UnsupportedMaterial, active_link, associated_image


_assets = OrderedDict()


def remember_asset(path, stamp, digest):
    # Each viewport snapshot can introduce fresh temporary paths. Eviction
    # only costs a content check on the next export to an existing file.
    _assets[path] = stamp, digest
    _assets.move_to_end(path)
    if len(_assets) > 4096:
        _assets.popitem(last=False)


def local_failure(exc):
    """Only recover at a named input boundary. A cancelled or broken job stops."""
    from .bridge import Cancelled
    if isinstance(exc, (Cancelled, MemoryError)):
        raise exc
    if isinstance(exc, OSError) and exc.errno in {
            errno.ENOSPC, errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.EROFS}:
        raise exc
    return f'{type(exc).__name__}: {exc}'


def store_asset(path, data, checkpoint=lambda: None):
    # An open session keys decoded assets by path and mtime. Recheck the
    # identity too, since different Blender processes can share a workspace.
    # Borrow contiguous NumPy buffers. Hash the same bytes that are written.
    data = memoryview(data).cast('B')
    def chunks():
        for offset in range(0, len(data), 4 * 1024 * 1024):
            checkpoint()
            yield data[offset:offset + 4 * 1024 * 1024]

    hasher = blake2b(digest_size=16)
    for chunk in chunks():
        hasher.update(chunk)
    digest = hasher.digest()
    def identity():
        st = path.stat()
        return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size
    if path.is_file():
        stamp = identity()
        if _assets.get(path) == (stamp, digest):
            return digest
        if stamp[-1] == len(data) and matches_file(path, chunks()):
            remember_asset(path, stamp, digest)
            return digest
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    scratch = Path(temporary.name)
    try:
        with temporary:
            for chunk in chunks():
                temporary.write(chunk)
        checkpoint()
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)
    remember_asset(path, identity(), digest)
    return digest


def matches_file(path, chunks):
    with path.open('rb') as source:
        for chunk in chunks:
            if source.read(len(chunk)) != chunk:
                return False
    return True


def native_exr_channels(data):
    """The native image decoder needs non-deep, unprefixed RGB channels."""
    import struct
    try:
        version = struct.unpack_from('<I', data, 4)[0]
        if version & (0x800 | 0x1000):  # Deep or multipart: snapshot Blender's selected pixels.
            return False
        position = 8
        while data[position]:
            end = data.index(b'\0', position)
            name = data[position:end]
            position = data.index(b'\0', end+1)+1  # Attribute type.
            size = struct.unpack_from('<I', data, position)[0]
            position += 4
            value = data[position:position+size]
            if len(value) != size:
                return False
            position += size
            if name == b'channels':
                names = set()
                channel = 0
                while value[channel]:
                    end = value.index(b'\0', channel)
                    names.add(value[channel:end])
                    # The native decoder rejects subsampling on every channel,
                    # including auxiliary channels outside RGB.
                    if struct.unpack_from('<ii', value, end+9) != (1, 1):
                        return False
                    channel = end+17  # Pixel type, linear flag, reserved bytes, XY sampling.
                return {b'R', b'G', b'B'} <= names
    except (IndexError, ValueError, struct.error):
        pass
    return False


IMAGE_WRAPS = {'REPEAT': 'repeat', 'EXTEND': 'clamp_to_edge', 'MIRROR': 'mirrored_repeat', 'CLIP': 'clamp_to_edge'}
IMAGE_FILTERS = {'Closest': 'nearest', 'Cubic': 'linear', 'Smart': 'linear', 'Linear': 'linear_mipmap_linear'}


class MaterialWriter:
    """Accumulate v2 scene fragments; bind returned IDs on an asset's materials.

    Export geometry with geometry.export_gltf to retain active/named UV aliases.
    Object/Normal coordinates need no UVs. Generated coordinates require their
    qualified source field; other meshes retain an explicit coordinate loss.
    """

    supports_holdout = False

    def __init__(self, directory, *, best_effort=False, curve_lookups=False, native_axes=False, cancelled=lambda: False):
        self.cancelled = cancelled
        self.native_axes = native_axes
        if curve_lookups and not best_effort:
            raise ValueError('curve lookup baking requires best_effort=True')
        self.best_effort = best_effort
        self.curve_lookups = curve_lookups
        self.curve_images = {}
        self.reports = {}
        self.asset_reports = []
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.images = {}
        self.materials = {}
        self.programs = {}
        self.image_keys = {}
        self.sky_images = {}

    def sky_image(self, node):
        """Sample an analytic Sky Texture over direction, independent of the surface."""
        from .material_sky import lookup
        direction = tuple(node.sun_direction)
        settings = (node.sky_type, direction, float(node.turbidity), float(node.ground_albedo))
        if settings in self.sky_images:
            return self.sky_images[settings]
        key = f'blender_sky_{len(self.sky_images)}'
        filename = key + '.exr'
        try:
            lookup(self.directory / filename, settings, self.cancelled)
        except (RuntimeError, OSError, ValueError) as error:
            raise UnsupportedMaterial(f'Sky Texture lookup failed: {error}') from error
        self.images[key] = dict(file=filename, color_space='Linear Rec.709', wrap_s='repeat',
                                wrap_t='clamp_to_edge', mag_filter='linear', min_filter='linear')
        self.sky_images[settings] = key
        return key

    def write_display(self, source, view_program, inputs):
        key = '__blender_display_curves'
        while key in self.programs or key in self.materials:
            key += '_'
        filename = key + '.slang'
        store_asset(self.directory / filename, source.encode())
        self.programs[key] = dict(file=filename)
        inputs = dict(inputs)
        if view_program in ('std/agx', 'blender/filmic'):
            import shutil
            name = 'agx' if view_program == 'std/agx' else 'filmic'
            filename = f'blender-{name}.exr'
            shutil.copyfile(Path(__file__).resolve().parents[2]/'libraries/blender'/f'{name}.exr', self.directory/filename)
            inputs['lut'] = {'image': {'file': filename, 'color_space': 'Linear Rec.709'}}
        self.materials[key] = dict(program=key, inputs=inputs)
        return key

    def curve_image(self, table):
        """Bake a context-free scalar transfer function, not a surface UV field."""
        import struct, zlib, math
        if len(table) < 2 or any(len(row) != 4 or any(not math.isfinite(x) for x in row) for row in table):
            raise UnsupportedMaterial('curve lookup needs finite RGBA samples')
        identity = tuple(table)
        if identity in self.curve_images:
            return self.curve_images[identity]
        low = [min(row[c] for row in table) for c in range(4)]
        span = [max(row[c] for row in table)-low[c] for c in range(4)]
        if any(x > 3.4028234663852886e38 for x in span):
            raise UnsupportedMaterial('curve lookup range exceeds shader float precision')
        pixels = bytes(max(0,min(255,round((row[c]-low[c])/span[c]*255))) if span[c] else 0
                       for row in table for c in range(4))
        key = f'blender_curve_{len(self.curve_images)}'
        filename = key+'.png'
        def chunk(kind, data):
            return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))
        data = (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',len(table),1,8,6,0,0,0))+
                chunk(b'IDAT',zlib.compress(b'\0'+pixels))+chunk(b'IEND',b''))
        store_asset(self.directory / filename, data)
        self.images[key] = dict(file=filename,color_space='Non-Color',wrap_s='clamp_to_edge',wrap_t='clamp_to_edge',
                                mag_filter='linear',min_filter='linear')
        result = dict(image=key,scale=span,offset=low,samples=len(table),
                      replacement='sampled curve transfer function; range-encoded PNG8 with 8-bit storage quantization')
        self.curve_images[identity] = result
        return result

    def image_input(self, node):
        try:
            return self.image(node)
        except UnsupportedMaterial:
            raise
        except Exception as exc:
            if not self.best_effort:
                raise
            reason = local_failure(exc)
            name = node.image.name if node.image else node.name
            raise UnsupportedMaterial(f'image {name!r}: {reason}') from exc

    def image(self, node):
        image = node.image
        if image.source not in ('FILE', 'GENERATED'):
            raise UnsupportedMaterial(f'image {image.name!r}: {image.source} is not translated')
        color_space = image.colorspace_settings.name
        fallback = None
        if color_space == '' and self.best_effort:
            floating_file = image.file_format in ('OPEN_EXR','OPEN_EXR_MULTILAYER','HDR')
            color_space = 'Linear Rec.709' if floating_file or (image.source == 'GENERATED' and image.is_float) else 'sRGB'
            fallback = f'Blender file-default {color_space}; unavailable source colour-space role'
        if color_space not in ('sRGB', 'Linear Rec.709', 'Non-Color'):
            raise UnsupportedMaterial(f'image {image.name!r}: unsupported colour space {color_space!r}')
        if node.extension not in IMAGE_WRAPS or node.interpolation not in IMAGE_FILTERS:
            raise UnsupportedMaterial(f'image node {node.name!r}: unsupported extension/interpolation')
        cache = (image.as_pointer(), node.extension, node.interpolation)
        if cache in self.image_keys:
            return self.image_keys[cache]
        key = f'blender_image_{len(self.images)}'
        # Filtering straight RGB loses the correlation between color and
        # coverage. Associate in scene-linear space before mip generation.
        if image.alpha_mode == 'STRAIGHT' and associated_image(image):
            if image.source == 'FILE' and not image.is_dirty and not image.packed_file:
                path = Path(bpy.path.abspath(image.filepath, library=image.library))
                if not path.is_file():
                    raise UnsupportedMaterial(f'image {image.name!r}: missing file {str(path)!r}')
            return self.float_image(image, key, cache, node, fallback)
        # Packed images may be float in Blender but still carry an ordinary
        # PNG/JPEG file. Preserve those bytes, precision and transfer function.
        data = bytes(image.packed_file.data) if image.packed_file and not image.is_dirty else None
        if data is None and image.source == 'FILE' and not image.is_dirty:
            path = Path(bpy.path.abspath(image.filepath, library=image.library))
            if not path.is_file():
                raise UnsupportedMaterial(f'image {image.name!r}: missing file {str(path)!r}')
            data = path.read_bytes()
        if data is not None:
            if data.startswith(b'\x89PNG\r\n\x1a\n'):
                suffix = '.png'
            elif data.startswith(b'\xff\xd8\xff'):
                suffix = '.jpg'
            elif data.startswith(b'v/1\x01'):
                if not native_exr_channels(data):
                    # Native decoding needs unprefixed RGB, unlike Blender render layers.
                    return self.float_image(image, key, cache, node, fallback)
                suffix = '.exr'
            elif data.startswith((b'#?RADIANCE', b'#?RGBE')):
                suffix = '.hdr'
            else:
                # Other Blender-readable formats (e.g. TGA or TIFF) need
                # the same pixel snapshot as an edited image.
                data = None
        if data is not None:
            if suffix in ('.exr', '.hdr'):
                import numpy as np
                if not len(image.pixels):
                    raise UnsupportedMaterial(f'image {image.name!r}: unavailable float pixels')
                pixels = np.empty(len(image.pixels), dtype=np.float32)
                image.pixels.foreach_get(pixels)
                if not np.isfinite(pixels).all():
                    raise UnsupportedMaterial(f'image {image.name!r}: nonfinite pixels')
            filename = key + suffix
            store_asset(self.directory / filename, data)
        else:
            if not len(image.pixels):
                raise UnsupportedMaterial(f'image {image.name!r}: no decoded pixels available')
            if image.is_float:
                return self.float_image(image, key, cache, node, fallback)
            filename = key + '.png'
            copy = image.copy()
            try:
                # Image.copy() reloads file pixels and omits unsaved generated pixels.
                import numpy as np
                pixels = np.empty(len(image.pixels), dtype=np.float32)
                image.pixels.foreach_get(pixels)
                copy.pixels.foreach_set(pixels)
                copy.update()
                copy.filepath_raw = str(self.directory / filename)
                copy.file_format = 'PNG'
                copy.save()  # save_render would apply the display transform.
            finally:
                bpy.data.images.remove(copy, do_unlink=False)
        nearest = node.interpolation == 'Closest'
        self.images[key] = dict(file=filename, color_space=color_space,
                                wrap_s=IMAGE_WRAPS[node.extension], wrap_t=IMAGE_WRAPS[node.extension],
                                mag_filter='nearest' if nearest else 'linear',
                                min_filter=IMAGE_FILTERS[node.interpolation])
        result = (dict(image=key,scale=[1.,1.,1.],offset=[0.,0.,0.],
                       reason='source colour-space role is unavailable',replacement=fallback) if fallback else key)
        self.image_keys[cache] = result
        return result

    def float_image(self, image, key, cache, node, fallback=None):
        """Snapshot dirty/generated scene-linear float pixels without an 8-bit codec."""
        import numpy as np
        if image.is_float and image.source != 'FILE' and image.colorspace_settings.name == 'sRGB':
            raise UnsupportedMaterial(f'float image {image.name!r}: generated pixels require a linear colour space')
        width, height = image.size
        if width == 0 or height == 0:
            raise UnsupportedMaterial(f'float image {image.name!r}: unavailable pixels')
        if image.channels not in (1,3,4):
            raise UnsupportedMaterial(f'float image {image.name!r}: unsupported channel count {image.channels}')
        raw = np.empty(width*height*image.channels, dtype=np.float32)
        image.pixels.foreach_get(raw)
        raw = raw.reshape(height,width,image.channels)
        if image.channels == 4:
            pixels = raw
        else:
            pixels = np.ones((height,width,4), dtype=np.float32)
            pixels[:,:,:3] = raw[:,:,:3] if image.channels == 3 else raw[:,:,:1]
        # Float buffers are already linear and associated. Image.pixels
        # exposes byte RGB in the image's transfer function, with straight alpha.
        if not image.is_float:
            if image.colorspace_settings.name in ('sRGB', ''):
                for row in range(0, height, 128):
                    rgb = pixels[row:row+128,:,:3]
                    rgb[:] = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            if associated_image(image):
                pixels[:,:,:3] *= pixels[:,:,3:4]
        if not np.isfinite(pixels).all():
            raise UnsupportedMaterial(f'float image {image.name!r}: nonfinite pixels')
        filename = key + '.exr'
        from .world_hdr import save_linear_exr
        # Unlinking a temporary ID in the live file invalidates Blender's
        # render graph between animation frames.
        with bpy.data.temp_data() as data:
            snapshot = data.images.new('__vork_float_image__', width=width, height=height,
                                       alpha=True, float_buffer=True)
            snapshot.colorspace_settings.name = 'Linear Rec.709'
            snapshot.pixels.foreach_set(pixels.ravel())
            save_linear_exr(snapshot, self.directory / filename, 'RGBA')
        nearest = node.interpolation == 'Closest'
        self.images[key] = dict(file=filename, color_space='Non-Color',
                                wrap_s=IMAGE_WRAPS[node.extension], wrap_t=IMAGE_WRAPS[node.extension],
                                mag_filter='nearest' if nearest else 'linear',
                                min_filter=IMAGE_FILTERS[node.interpolation])
        result = (dict(image=key,scale=[1.,1.,1.],offset=[0.,0.,0.],
                       reason='source colour-space role is unavailable',replacement=fallback) if fallback else key)
        self.image_keys[cache] = result
        return result

    def _medium(self, key, material, output):
        from .volume import homogeneous
        substitutions = []

        def report(node, socket, reason, replacement):
            substitutions.append(dict(material=material.name, node=node.name, socket=socket,
                                      reason=reason, replacement=replacement))

        try:
            source, inputs = homogeneous(output.inputs['Volume'], report=report if self.best_effort else None)
            if getattr(self, 'fog_range', None):
                source, inputs = self.fog_range.mesh(inputs)
        except ValueError as error:
            raise UnsupportedMaterial(f'{material.name}: {error}') from error
        filename = key + '.slang'
        store_asset(self.directory / filename, source.encode())
        self.programs[key] = dict(file=filename)
        self.materials[key] = dict(program=key, inputs=inputs)
        self.reports[key] = dict(material=material.name, status='partial' if substitutions else 'translated',
                                 substitutions=substitutions, bakes=[], medium=True, program=key)
        return key

    def write(self, material, *, bake_object=None, bake_resolution=None, available_attributes=None, attribute_images=None, uv0_attributes=(), closed=False):
        return self._write(f'blender_material_{len(self.materials)}', material,
                           bake_object=bake_object, bake_resolution=bake_resolution,
                           available_attributes=available_attributes, attribute_images=attribute_images,
                           uv0_attributes=uv0_attributes, closed=closed)

    def _write(self, key, material, *, bake_object=None, bake_resolution=None, available_attributes=None, attribute_images=None, uv0_attributes=(), closed=False):
        from . import scene_origin
        target = self.target if hasattr(self, 'target') else scene_origin.target(bpy.context.scene)
        output = material.node_tree.get_output_node(target) if material.use_nodes else None
        from .volume import empty_volume
        volume = output is not None and not empty_volume(output.inputs['Volume'])
        # A medium-only program would discard the visible interface. In
        # best-effort mode preserve the surface graph and
        # bind its interior separately when the evaluated part is closed.
        mixed = volume and self.best_effort and active_link(output.inputs['Surface']) is not None
        if volume and not mixed:
            if active_link(output.inputs['Surface']) or active_link(output.inputs['Displacement']):
                raise UnsupportedMaterial(
                    f'{material.name}: mixed surface/displacement and Volume export not supported; '
                    'put homogeneous fog on a separate closed mesh with only Volume connected, '
                    'or disconnect Volume for a surface-only export; see vork help fog')
            return self._medium(key, material, output)
        bakes, baked = [], {}
        if (bake_object is None) != (bake_resolution is None):
            raise ValueError('value baking requires both bake_object and bake_resolution')
        def bake(socket):
            from .bake import bake_value
            pointer = socket.as_pointer()
            if pointer not in baked:
                image = f'blender_image_{len(self.images)}'
                filename = image + '.exr'
                receipt = bake_value(material, socket, bake_object, self.directory / filename, bake_resolution)
                from types import SimpleNamespace
                loaded = bpy.data.images.load(str(self.directory / filename), check_existing=False)
                try:
                    loaded.colorspace_settings.name = 'Linear Rec.709'
                    encoded = self.image(SimpleNamespace(image=loaded, extension='EXTEND', interpolation='Linear', name='value bake'))
                finally:
                    self.image_keys.pop((loaded.as_pointer(), 'EXTEND', 'Linear'), None)
                    bpy.data.images.remove(loaded)
                receipt['encoding'] = encoded if isinstance(encoded, dict) else dict(image=encoded, storage='native float EXR')
                bakes.append(receipt)
                baked[pointer] = encoded
            return baked[pointer]
        compiler = Compiler(material, self.image_input, engine=target,
                            best_effort=self.best_effort,
                            sky_input=self.sky_image if self.best_effort else None,
                            bake_input=bake if bake_object is not None else None,
                            curve_input=self.curve_image if self.curve_lookups else None,
                            available_attributes=available_attributes, attribute_images=attribute_images)
        interior = None
        if mixed and closed:
            try:
                interior = self._medium(key+'_medium', material, output)
            except UnsupportedMaterial as exc:
                compiler.report(output, 'Volume', str(exc), 'omit volume and keep surface')
            compiler.separate_volume = True
        compiler.native_axes = self.native_axes
        compiler.supports_holdout = self.supports_holdout
        compiler.active_uv_aliases = uv0_attributes
        inputs = None if mixed else translate_openpbr(compiler, output, uv0_attributes)
        program = 'std/openpbr'
        if inputs is None:
            source, inputs = compiler.compile()
            filename = key + '.slang'
            store_asset(self.directory / filename, source.encode())
            self.programs[key] = dict(file=filename)
            program = key
        elif inputs['geometry_opacity'] != 1.:
            compiler.report_transparent_shadows()
        self.reports[key] = dict(material=material.name, program=program,
                                 status='partial' if compiler.substitutions else 'translated',
                                 substitutions=compiler.substitutions,
                                 object_specific=compiler.object_specific,
                                 bakes=bakes+[dict(**r,frame=float(bpy.context.scene.frame_current_final)) for r in compiler.curve_bakes])
        if interior:
            self.reports[key]['interior'] = interior
            self.reports[key]['substitutions'].extend(self.reports[interior]['substitutions'])
            if self.reports[key]['substitutions']:
                self.reports[key]['status'] = 'partial'
        if compiler.holdout:
            self.reports[key]['holdout'] = True
        self.materials[key] = dict(program=program, inputs=inputs,
                                   double_sided=not material.use_backface_culling,
                                   opacity='transmittance' if material.surface_render_method == 'BLENDED' else 'coverage')
        return key

    def write_asset(self, filepath, *, bake_resolution=None):
        """Bind material variants to actual exported primitive UV signatures.

        A shared Blender material may occur on meshes with and without UVs. Split
        only the file's material table; geometry bytes and source datablocks stay
        untouched. Index bindings remain unambiguous even for duplicate names.
        """
        import copy
        import json
        import struct
        path = Path(filepath)
        data = path.read_bytes()
        binary = data[:4] == b'glTF'
        if binary:
            size, kind = struct.unpack_from('<II', data, 12)
            if kind != 0x4E4F534A:
                raise ValueError('GLB has no initial JSON chunk')
            document = json.loads(data[20:20+size])
        else:
            document = json.loads(data)
        if bake_resolution is not None and (not isinstance(bake_resolution,int) or bake_resolution<=0):
            raise ValueError('value bake resolution must be a positive integer')
        from .geometry import _BAKE_SOURCE
        from collections import Counter
        from .render_geometry import direct_render_objects
        direct=direct_render_objects(bpy.context.view_layer.layer_collection)
        nodes=document.get('nodes',[])
        occurrences=Counter(node.get('extras',{}).get(_BAKE_SOURCE) for node in nodes if 'mesh' in node)
        contexts=[]
        if bake_resolution is None:
            contexts=[(mesh,None) for mesh in document.get('meshes',[])]
        else:
            # glTF can share one mesh across source objects. Split its JSON
            # primitive table, preserving shared geometry/accessor bytes, before
            # assigning object-specific baked material variants.
            for node in nodes:
                source=node.get('extras',{}).get(_BAKE_SOURCE)
                if 'mesh' not in node:
                    continue
                candidates=[obj for obj in bpy.data.objects if obj.name==source]
                obj=candidates[0] if len(candidates)==1 else None
                if obj is None or obj.type!='MESH' or obj not in direct or occurrences[source]!=1:
                    self.asset_reports.append(dict(file=str(path),object=source,
                        reason='value baking requires one identified direct source mesh occurrence',
                        replacement='retain translated sockets and reported destination defaults'))
                    obj=None
                mesh=copy.deepcopy(document['meshes'][node['mesh']])
                node['mesh']=len(document['meshes']);document['meshes'].append(mesh)
                contexts.append((mesh,obj))
        for node in nodes:
            extras=node.get('extras',{})
            extras.pop(_BAKE_SOURCE,None)
            if not extras:node.pop('extras',None)
        variants, bindings = {}, {}
        materials = document.get('materials', [])
        original_count = len(materials)
        for mesh,bake_object in contexts:
            for primitive in mesh.get('primitives', []):
                index = primitive.get('material')
                if index is None:
                    continue
                if index >= original_count:
                    raise ValueError('primitive references a missing source material')
                source = materials[index]
                material = bpy.data.materials.get(source.get('name', ''))
                if material is None:
                    self.asset_reports.append(dict(file=str(path), material=source.get('name'), reason='source Blender material unavailable', replacement='retain emitted glTF material'))
                    continue  # Retain the emitted glTF material when source is unavailable.
                accessors = primitive.get('attributes', {})
                attributes = frozenset(k for k in accessors if k.startswith(('_VORK_UV_', '_VORK_COLOR_', '_VORK_1_GENERATED')))
                # A source name can have different widths on different meshes.
                attributes |= frozenset(k + '_' + document['accessors'][v]['type']
                                        for k, v in accessors.items() if k.startswith('_VORK_NUM_'))
                uv0 = accessors.get('TEXCOORD_0')
                uv0_attributes = frozenset(k for k in attributes if k.startswith('_VORK_UV_') and accessors[k] == uv0)
                shared_identity = index, attributes, uv0_attributes
                own_identity = (*shared_identity, bake_object)
                identity = shared_identity if bake_resolution is None or shared_identity in variants else own_identity
                if identity not in variants:
                    key = self.write(material, available_attributes=attributes, uv0_attributes=uv0_attributes,
                                     bake_object=bake_object, bake_resolution=bake_resolution if bake_object is not None else None)
                    if not self.reports[key].get('object_specific', False):
                        identity = shared_identity
                    target = len(materials)
                    materials.append(copy.deepcopy(source))
                    variants[identity] = target
                    bindings[f'#{target}'] = key
                    self.reports[key]['source_material_index'] = index
                    self.reports[key]['attributes'] = sorted(attributes)
                primitive['material'] = variants[identity]
        if bake_resolution is not None:
            # Per-object variants replace the original primitive tables. Keep
            # only referenced meshes; accessor and buffer storage remains shared.
            used = sorted({node['mesh'] for node in nodes if 'mesh' in node})
            remap = {old: new for new, old in enumerate(used)}
            document['meshes'] = [document['meshes'][old] for old in used]
            for node in nodes:
                if 'mesh' in node: node['mesh'] = remap[node['mesh']]
        if binary:
            encoded = json.dumps(document, separators=(',', ':')).encode()
            encoded += b' ' * (-len(encoded) % 4)
            tail = data[20+size:]
            path.write_bytes(struct.pack('<III', 0x46546C67, 2, 20+len(encoded)+len(tail))
                             + struct.pack('<II', len(encoded), kind) + encoded + tail)
        else:
            path.write_text(json.dumps(document, separators=(',', ':'))+'\n')
        return bindings
