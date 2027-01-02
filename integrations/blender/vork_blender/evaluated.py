# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate the render dependency graph without invoking Blender operators."""
import json
from hashlib import blake2b
from uuid import uuid4
from pathlib import Path

import bpy
import numpy as np
from .material_export import MaterialWriter, local_failure, store_asset
from .geometry import uv_attribute, color_attribute, numeric_attribute
from .source_coordinates import GENERATED, generated_values, needs_generated, evaluated_space
from .fields import density, finite, require_finite, strands, particle_paths
from .materials import UnsupportedMaterial
from .world import UnsupportedWorld
from .pose import affine_factors, basis_matrix
from .shot import camera, light
from .visibility import flags, path_systems
from .world import translate, preprocess_image
from .world_hdr import write_image


def array(collection, name, width=1, dtype=np.float32):
    data = np.empty(len(collection)*width, dtype)
    collection.foreach_get(name, data)
    return data.reshape(-1, width) if width > 1 else data


def shader_requirements(ob, slots=None):
    from . import occlusion
    requests = set()
    names, seen, tangent_maps, uv_maps = set(), set(), set(), set()
    def visit(tree):
        if not tree or tree in seen:
            return
        seen.add(tree)
        for node in tree.nodes:
            if node.type == 'GROUP':
                visit(node.node_tree)
            elif node.type == 'AMBIENT_OCCLUSION' and not node.mute and any(o.is_linked for o in node.outputs):
                spec = occlusion.request(node)
                if spec:
                    requests.add(spec)
            elif node.type == 'ATTRIBUTE' and node.attribute_type == 'GEOMETRY':
                names.add(node.attribute_name)
            elif node.type == 'UVMAP':
                uv_maps.add(node.uv_map)
            elif ((node.type == 'TEX_COORD' and node.outputs['UV'].is_linked)
                  or node.type in {'TEX_IMAGE', 'TANGENT'}):
                uv_maps.add('')
            elif node.type == 'NORMAL_MAP' and node.space == 'TANGENT':
                tangent_maps.add(node.uv_map)
                uv_maps.add(node.uv_map)
            elif node.type == 'VERTEX_COLOR':
                names.add(node.layer_name)
    for slot in (ob.material_slots if slots is None else slots):
        if slot.material:
            visit(slot.material.node_tree)
    return frozenset(names), frozenset(tangent_maps), frozenset(uv_maps), needs_generated(ob), frozenset(requests)


# Blender can sum shared tangent contributions in a different order on
# each evaluation. Retain the derived stream for one snapshot, keyed by
# its inputs before UV conversion. Never compare floats with a tolerance.
_previous_tangents = {}


def tangent_stream(mesh, layer, uv, fields, vertices, loops, current):
    if current is not None:
        digest = blake2b(digest_size=32)
        for data in (vertices, loops, fields['POSITION'], fields['NORMAL'], uv,
                     array(mesh.polygons, 'loop_total', dtype=np.int32),
                     array(mesh.polygons, 'use_smooth', dtype=bool)):
            digest.update(data.nbytes.to_bytes(8, 'little'))
            digest.update(data)
        key = digest.digest()
        found = current.get(key, _previous_tangents.get(key))
        if found is not None:
            current[key] = found
            return found
    try:
        mesh.calc_tangents(uvmap=layer.name)
    except RuntimeError:
        # Without TANGENT the shader compiler reports the affected socket.
        return None
    result = np.column_stack((array(mesh.loops, 'tangent', 3),
                              array(mesh.loops, 'bitangent_sign')))
    if current is not None:
        current[key] = result
    return result


def shader_fields(ob, mesh, fields, vertices, loops, tangents, matrix, requirements, warn):
    original = ob.original
    names, tangent_maps, uv_maps, generated, requests = requirements or shader_requirements(ob)
    if requests:
        from . import occlusion
        occlusion.export(mesh, ob.matrix_world if matrix is None else matrix, fields, requests)
    if generated:
        space = evaluated_space(original, True)
        if space:
            center, size = (np.asarray(v, np.float32) for v in space)
            fields[GENERATED] = (fields['POSITION'] - center) / (2 * size) + .5
        else:
            values = generated_values(original)
            if values is not None and len(values) == len(mesh.vertices)*3:
                fields[GENERATED] = np.asarray(values).reshape(-1, 3)[vertices]
    for layer in mesh.uv_layers:
        if layer.name not in uv_maps and not (layer.active_render and '' in uv_maps):
            continue
        uv = array(layer.data, 'uv', 2)
        if not finite(uv):
            if warn is None:
                raise ValueError(f'Nonfinite UV map {layer.name!r}')
            warn(f'Nonfinite UV map {layer.name!r}', 'UV map omitted', ob.name,
                 fix='Repair the UV map or the modifier producing it')
            continue
        if layer.active_render and ('' in tangent_maps or layer.name in tangent_maps):
            stream = tangent_stream(mesh, layer, uv, fields, vertices, loops, tangents)
            if stream is not None:
                fields['TANGENT'] = stream
        uv[:, 1] = 1 - uv[:, 1]
        fields[uv_attribute(layer.name)] = uv
        if layer.active_render:
            fields['TEXCOORD_0'] = fields[uv_attribute()] = uv
    colors = mesh.color_attributes
    active = colors[colors.render_color_index].name if 0 <= colors.render_color_index < len(colors) else None
    if '' in names and active:
        names = names.union((active,))
    for name in sorted(names):
        attr = mesh.attributes.get(name)
        if not attr or attr.domain not in ('POINT', 'CORNER', 'FACE'):
            continue
        spec = {'FLOAT': ('value', 1), 'FLOAT2': ('vector', 2), 'FLOAT_VECTOR': ('vector', 3),
                'BYTE_COLOR': ('color', 4), 'FLOAT_COLOR': ('color', 4)}.get(attr.data_type)
        if not spec:
            continue
        values = array(attr.data, *spec)
        if attr.domain == 'POINT':
            values = values[vertices]
        elif attr.domain == 'FACE':
            values = np.repeat(values, array(mesh.polygons, 'loop_total', dtype=np.int32), axis=0)
        if spec[0] == 'color':
            fields[color_attribute(name)] = values
            if active == name:
                fields[color_attribute()] = values
        else:
            fields[numeric_attribute(name)] = values


def closed_boundary(points, indices):
    """Match renderer edge checks after welding loop vertices at exact positions."""
    if not np.isfinite(points).all():
        return False
    faces = indices.reshape(-1, 3)
    a, b, c = points[faces].astype(np.float64).transpose(1, 0, 2)
    faces = faces[np.any(np.cross(b-a, c-a), axis=1)]
    if not len(faces):
        return False
    _, welded = np.unique(points, axis=0, return_inverse=True)
    vertices = welded.reshape(-1)[faces].astype(np.uint64)
    ends = np.roll(vertices, -1, axis=1)
    edges = (np.minimum(vertices, ends) << 32) | np.maximum(vertices, ends)
    forward = np.sort(edges[vertices < ends])
    reverse = np.sort(edges[vertices > ends])
    return np.array_equal(forward, reverse) and not np.any(forward[1:] == forward[:-1])


def indexed_corners(fields, vertices, vertex_count, loops):
    """Share a vertex's first corner wherever every exported bit agrees."""
    rows = np.arange(len(vertices), dtype=np.int32)
    first = np.full(vertex_count, len(rows), dtype=np.int32)
    np.minimum.at(first, vertices, rows)
    source = first[vertices]
    del first
    columns = {id(v): v for v in fields.values()}
    # Compare in blocks so wide attributes need no mesh-sized gather.
    # Positions came directly from the same vertex. Compare other fields
    # as bytes to preserve signed zeros, split normals and shader seams.
    for values in columns.values():
        if values is fields['POSITION']:
            continue
        width = values.nbytes // len(values)
        bits = np.ascontiguousarray(values).view(f'V{width}').reshape(-1)
        for start in range(0, len(rows), 65536):
            block = slice(start, start + 65536)
            refs = source[block]
            different = bits[block] != bits[refs]
            np.copyto(refs, rows[block], where=different)
    keep = source == rows
    if keep.all():
        return fields, loops
    # Reuse the old row numbers for the compact indices.
    np.cumsum(keep, out=rows)
    rows -= 1
    indices = rows[source][loops]
    selected = np.flatnonzero(keep)
    packed = {key: np.take(v, selected, axis=0) for key, v in columns.items()}
    return {name: packed[id(v)] for name, v in fields.items()}, indices


def triangles(mesh, ob, checkpoint=lambda: None, matrix=None, requirements=None, tangents=None, warn=None):
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        return
    loops = array(mesh.loop_triangles, 'loops', 3, np.int32)
    checkpoint()
    slots = array(mesh.loop_triangles, 'material_index', dtype=np.int32)
    vertices = array(mesh.loops, 'vertex_index', dtype=np.int32)
    fields = {'POSITION': array(mesh.vertices, 'co', 3)[vertices],
              'NORMAL': array(mesh.corner_normals, 'vector', 3)}
    checkpoint()
    require_finite(fields['POSITION'], 'mesh positions')
    require_finite(fields['NORMAL'], 'mesh normals')
    shader_fields(ob, mesh, fields, vertices, loops, tangents, matrix, requirements, warn)
    for name, values in list(fields.items()):
        if name not in {'POSITION', 'NORMAL', 'TEXCOORD_0'} and not name.startswith('_VORK_UV_') and not finite(values):
            if warn is None:
                raise ValueError(f'Nonfinite mesh attribute {name!r}')
            warn(f'Nonfinite mesh attribute {name!r}', 'Attribute omitted', ob.name,
                 fix='Repair the attribute or the modifier producing it')
            del fields[name]
    checkpoint()
    fields, loops = indexed_corners(fields, vertices, len(mesh.vertices), loops)
    if slots.min() == slots.max():
        yield int(slots[0]), fields, loops.ravel().view('<u4')
        return
    for slot in np.unique(slots):
        checkpoint()
        used, indices = np.unique(loops[slots == slot].ravel(), return_inverse=True)
        selected = {key: v[used] for key, v in {id(v): v for v in fields.values()}.items()}
        yield int(slot), {k: selected[id(v)] for k, v in fields.items()}, indices.astype('<u4')
        del selected, used, indices


class Refusal(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def path_profile(cycles, warn):
    """Apply only explicitly authored limits, preserving std/path defaults."""
    limits = {}
    for field, key in (('max_bounces', 'bounces'), ('diffuse_bounces', 'diffuse'),
                       ('glossy_bounces', 'glossy'), ('transmission_bounces', 'transmission'),
                       ('volume_bounces', 'volume'), ('transparent_max_bounces', None),
                       ('min_light_bounces', None), ('min_transparent_bounces', None)):
        if not cycles.is_property_set(field):
            continue
        value = getattr(cycles, field)
        if key is None or value > 255:
            reason = 'No corresponding path setting' if key is None else 'Maximum is 255'
            warn(f'Cycles {field}={value}', reason + '. Using the path default.')
        else:
            limits[key] = value if key == 'bounces' else dict(bounces=value)
    return dict(version=1, base='std/path', secondary=limits)


class FrameMaterials(MaterialWriter):
    supports_holdout = True

    def __init__(self, root, current, previous, dirty, cancelled=lambda: False):
        super().__init__(root, best_effort=True, native_axes=True, cancelled=cancelled)
        self.current, self.previous, self.dirty = current, previous, dirty

    def image(self, node):
        image = node.image
        if not image or image.is_dirty or image.source != 'FILE':
            return super().image(node)
        source = None
        if not image.packed_file:
            # An external edit or relink need not tag the Blender image.
            path = Path(bpy.path.abspath(image.filepath, library=image.library))
            try:
                source = path, FilmFrame.stamp(path)
            except OSError:
                return super().image(node)
        uid = image.original.session_uid
        key = uid, source, image.colorspace_settings.name, image.alpha_mode, node.extension, node.interpolation
        if key in self.current.images:
            return self.current.images[key][0]
        entry = self.previous.images.get(key) if self.previous and uid not in self.dirty else None
        # Viewport images own their directory. Film images have positional
        # filenames, so reassignment must not reuse another slot's file.
        if entry and (entry[2] is not None or entry[0] == f'blender_image_{len(self.images)}'):
            _, descriptor, owner = entry
            binding = f'blender_image_{len(self.images)}'
            self.images[binding] = descriptor.copy()
        else:
            binding = super().image(node)
            if not isinstance(binding, str):
                return binding
            owner = None if isinstance(self.current, FilmFrame) else self.current.directory
            descriptor = self.images[binding]
            if owner is not None:
                descriptor['file'] = str(Path(owner.name)/descriptor['file'])
        self.current.images[key] = binding, descriptor, owner
        return binding


class ViewMaterials(FrameMaterials):
    def sky_image(self, node):
        # The F12 lookup launches another Blender and waits for a bake.
        raise UnsupportedMaterial("Analytic material skies require the F12 bake")

    def __init__(self, root, current, previous, dirty):
        super().__init__(root, current, previous, dirty)
        self.slot_records = {}

    def _write(self, key, material, **kwargs):
        result = super()._write(key, material, **kwargs)
        row = self.materials[key]
        if row.get('program') == key and not self.reports[key].get('medium'):
            # Keep built-in surfaces, media and lights intact. For a custom
            # surface use the viewport colour or the sole BSDF's socket tint.
            color = material.diffuse_color[:3]
            inputs = {}
            if material.use_nodes:
                nodes = [n for n in material.node_tree.nodes
                         if n.type in {'BSDF_PRINCIPLED', 'EMISSION'} and n.outputs[0].is_linked]
                bsdfs = [n for n in nodes if n.type == 'BSDF_PRINCIPLED']
                if len(bsdfs) == 1:
                    color = bsdfs[0].inputs['Base Color'].default_value[:3]
                for node in nodes:
                    if node.type == 'EMISSION':
                        rgb = node.inputs['Color'].default_value[:3]
                        peak = max(1., *rgb)
                        inputs.update(emission_color=[max(0., c)/peak for c in rgb],
                                      emission_luminance=max(0., node.inputs['Strength'].default_value)*peak)
                        break
            # Convert HDR socket colours to a bounded diffuse reflectance.
            inputs['base_color'] = [max(0., c)/max(1., *color) for c in color]
            self.current.plain[key] = dict(row, program='std/openpbr', inputs=inputs)
        return result

    def for_slot(self, binding, slot):
        # Two slots sharing a finish can be reassigned independently. Give
        # each slot index its own editable row while sharing translation and
        # retaining instancing across objects with the same bindings.
        if self.materials.get(binding, {}).get('program') != 'std/openpbr':
            return binding
        records = self.slot_records.setdefault(binding, {})
        if slot not in records:
            if not records:
                records[slot] = binding
            else:
                key = f'blender_material_{len(self.materials)}'
                self.materials[key] = self.materials[binding]
                self.reports[key] = self.reports[binding]
                records[slot] = key
        return records[slot]


class Environment:
    """Copy evaluated pixels once. Encode and split the HDR on the session thread."""
    def __init__(self, key, directory, image):
        self.key, self.directory = key, directory
        self.path = (directory if isinstance(directory, Path) else Path(directory.name))/'world.hdr'
        w, h = image.size
        pixels = np.empty(w*h*image.channels, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        self.rgb = pixels.reshape(h, w, image.channels)[:, :, :3]
        # Validate while the World can still be omitted from the scene.
        if not w or not h or self.rgb.shape[2] != 3 or not np.isfinite(self.rgb).all():
            raise ValueError("Missing or nonfinite World pixels")
        self.clipped = (self.rgb < 0).any()
        if self.clipped:
            np.maximum(self.rgb, 0, out=self.rgb)
        self.split = None

    def prepare(self, env, angle):
        if self.split is None:
            from .world_hdr import write_hdr
            write_hdr(self.path, self.rgb)
            split = dict(name=env['name'])
            preprocess_image(split, self.path.parent, self.key[1])
            if 'material' in split and not isinstance(self.directory, Path):
                for item in split['material']['inputs'].values():
                    descriptor = item['image']
                    descriptor['file'] = str(self.path.parent/descriptor['file'])
            self.split = split
            self.rgb = None
        if 'material' in self.split:
            env['material'] = self.split['material']
            if 'children' in self.split:
                env['children'] = [dict(light, angle=angle, energy=light['energy']*env['energy'],
                                        color=[v*t for v, t in zip(light['color'], env['color'])])
                                   for light in self.split['children']]


def frame_environment(world, sc, current, previous, dirty, warn):
    image = world.image
    key = image.original.session_uid, sc.world.sun_threshold, image.colorspace_settings.name
    if (previous and previous.world and previous.world.key == key and key[0] not in dirty
            and not image.is_dirty and image.source == 'FILE'):
        current.world = previous.world
    else:
        current.world = Environment(key, current.directory, image)
    if current.world.clipped:
        warn('Negative environment radiance', 'Negative channels clipped to zero', 'World',
             fix='Use a nonnegative linear HDR image')
    current.environment = world.environment, sc.world.sun_angle
    return str(current.world.path)


class FilmFrame:
    """One render engine's last successful export, without any Blender handles."""
    def __init__(self, graph, root, *, animation=False):
        self.generation = uuid4().hex
        self.animation = animation
        self.exposure = None
        self.external_images = False
        self.camera_dependent_world = False
        self.source_target = None
        self.view = None
        self.warnings = []
        self.size = None
        self.identity = (root, graph.as_pointer(), graph.scene_eval.original.session_uid,
                         graph.view_layer.name)
        self.frame = graph.scene_eval.frame_current_final
        self.parts = {}
        self.closed_parts = {}
        self.columns = {}
        self.hair = {}
        self.files = {}
        self.directory = root
        self.images = {}
        self.world = None
        self.sky = None
        self.sky_warnings = []
        self.dirty = set()
        self.geometry_dirty = set()

    def retain_scene(self, previous, scene, size, updates):
        if not (self.animation and previous and previous.animation and previous.view
                and previous.size == size and self.frame != previous.frame
                and self.source_target == previous.source_target
                and not previous.camera_dependent_world
                and not previous.external_images and not previous.dirty and scene.camera):
            return False
        # Only camera placement and optics can change. A scene action,
        # modifier, simulation or material update requires a fresh traversal.
        camera = scene.camera
        allowed = {camera.original.session_uid, camera.data.original.session_uid}
        for obj in (camera, camera.data):
            if obj.animation_data and obj.animation_data.action:
                allowed.add(obj.animation_data.action.original.session_uid)
        return all(u.id.original.session_uid in allowed for u in updates)

    def inherit(self, previous):
        self.generation = previous.generation
        self.parts, self.hair = previous.parts, previous.hair
        self.closed_parts = previous.closed_parts
        self.columns = previous.columns
        self.images, self.world = previous.images, previous.world
        self.sky, self.sky_warnings = previous.sky, previous.sky_warnings
        self.files, self.warnings = previous.files, previous.warnings

    def share_meshes(self, doc):
        """Publish one column per typed payload and one geometry per binding.

        Keep positional files and descriptors in the frame cache independent:
        either object can change while the other reuses its previous export.
        """
        buffers = doc['buffers'] = doc['buffers'].copy()
        first = {}
        aliases = {}
        for name, digest in self.columns.items():
            buf = buffers[name]
            key = (buf['type'], buf['count'], digest)
            aliases[name] = first.setdefault(key, name)
            if aliases[name] != name:
                del buffers[name]
        parts = {}
        shared = {}
        for name, part in list(doc['geometry'].items()):
            if part.get('indices') not in aliases:
                continue
            indices = aliases[part['indices']]
            attrs = {k: aliases[v] for k, v in part['attributes'].items()}
            key = (indices, tuple(sorted(attrs.items())))
            owner = parts.setdefault(key, name)
            if owner == name:
                doc['geometry'][name] = dict(part, indices=indices, attributes=attrs)
            else:
                shared[name] = owner
                del doc['geometry'][name]
        def redirect(nodes):
            for node in nodes:
                if node.get('geometry') in shared:
                    node['geometry'] = shared[node['geometry']]
                if 'children' in node:
                    redirect(node['children'])
        if shared:
            redirect(doc['nodes'])

    def observe(self, graph):
        # frame_set replaces graph.updates. Keep the intervening changes
        # between the last shutter pose, frame reset and next exposure.
        for update in graph.updates:
            uid = update.id.original.session_uid
            self.dirty.add(uid)
            if update.is_updated_geometry:
                self.geometry_dirty.add(uid)

    @staticmethod
    def stamp(path):
        st = path.stat()
        return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size

    def current(self, previous):
        if not previous or previous.identity != self.identity:
            return False
        # The workspace lock is released between frames. Another exporter
        # may have replaced the streams while this graph was idle.
        try:
            return all(self.stamp(path) == stamp for path, stamp in previous.files.items())
        except FileNotFoundError:
            return False


def snapshot(graph, root, *, viewport=None, film=None, previous=None, track_motion=False, cancelled=lambda: False, space=None):
    def checkpoint():
        if cancelled():
            from .bridge import Cancelled
            raise Cancelled()

    checkpoint()
    global _previous_tangents
    tangents = {}
    sc = graph.scene_eval
    r = sc.render
    from .camera import film_size
    size = film_size(r)
    current = viewport or film
    if film and not film.current(previous):
        previous = None
    updates = list(graph.updates) if current else []
    dirty = {u.id.original.session_uid for u in updates}
    geometry_dirty = {u.id.original.session_uid for u in updates if u.is_updated_geometry}
    if film and previous:
        dirty.update(previous.dirty)
        geometry_dirty.update(previous.geometry_dirty)
    if not dirty and previous and previous.frame == sc.frame_current_final:
        previous = None
    if viewport:
        viewport.frame = sc.frame_current_final
    writer = (ViewMaterials(root, viewport, previous, dirty) if viewport else
              FrameMaterials(root, film, previous, dirty, cancelled) if film else
              MaterialWriter(root, best_effort=True, native_axes=True, cancelled=cancelled))
    field_specs = {}
    issues, nodes, geometry, buffers, bindings, meshes = [], [], {}, {}, {}, {}
    def warn(reason, detail, obj='', material='', node='', fix=''):
        issues.append(dict(object=obj, material=material, node=node,
                           reason=reason, effect=detail, alternative=fix))
    def record_motion():
        # Compare the evaluated source sent to the session before stochastic
        # sampling. Identical adjacent frames can also be deliberate holds.
        state = root/'last-frame.json'
        files = {root/'shot.json', root/'path.json'}
        for table in (() if film else (buffers, writer.programs, writer.images)):
            files.update(root/entry['file'] for entry in table.values() if 'file' in entry)
        signature = {str(path): stamp[3] for path, stamp in film.files.items()} if film else {}
        signature.update({str(path): path.stat().st_mtime_ns for path in files
                          if str(path) not in signature and path.is_file()})
        if film and film.view:
            signature['view'] = film.view
        if state.exists():
            last = json.loads(state.read_text())
            if (last['scene'] == [bpy.data.filepath, sc.name] and last['frame']+1 == sc.frame_current
                    and last['signature'] == signature):
                warn('Unchanged evaluated frame', 'No exported change since the preceding frame',
                     fix='Check animation, simulation caches and whether the hold is intentional')
        store_asset(state, json.dumps(dict(scene=[bpy.data.filepath, sc.name], frame=sc.frame_current,
                                          signature=signature)).encode())

    from . import scene_origin
    from .fog_range import FogRange
    target = writer.target = scene_origin.target(sc, warn)
    custom_range = target == 'EEVEE' and sc.eevee.use_volume_custom_range
    writer.fog_range = FogRange.camera(sc) if custom_range and not viewport else None
    camera_node = None
    if film:
        film.source_target = target
        film.size = size
        if film.animation and sc.camera:
            optics = {}
            camera_node = camera(sc, graph, size, optics, writer, root, True, warn)
            binding = optics['camera-optics']
            if binding['program'] == 'std/camera':
                film.view = dict(translation=camera_node['translation'], rotation=camera_node['rotation'],
                                 **binding['inputs'])
                if film.retain_scene(previous, sc, size, updates):
                    film.inherit(previous)
                    issues.extend(item.copy() for item in film.warnings)
                    if track_motion:
                        record_motion()
                    return size, issues
    camera_issue_count = len(issues)
    if r.use_border:
        warn('Render region', 'Renders the full camera and crops to the region',
             fix='Reduce resolution for faster previews')
    if r.use_motion_blur and any(layer.use_pass_z or layer.use_pass_normal or layer.use_pass_diffuse_color
                                 for layer in sc.view_layers if layer.use):
        warn('Motion blur passes', 'Depth, Normal and Diffuse Color use the last shutter sample',
             fix='Disable motion blur to export these passes at frame time')
    if r.use_multiview:
        raise Refusal('multiview', 'Stereo and multiview are unavailable. Disable Stereoscopy and render one camera at a time.')
    for layer in sc.view_layers:
        if not layer.use:
            continue
        if layer.material_override:
            warn('Layer material override', f'{layer.name} uses the original object materials',
                 fix='Assign the override material to the objects before rendering')
        for prop, label in [('cryptomatte_object', 'Cryptomatte Object'), ('cryptomatte_material', 'Cryptomatte Material'),
                            ('cryptomatte_asset', 'Cryptomatte Asset')]:
            if getattr(layer, 'use_pass_'+prop, False):
                warn('Cryptomatte IDs', f'{label} uses exported node and material addresses, not Blender names',
                     fix='Use full-float multilayer EXR and check IDs after topology changes')
    comp = getattr(sc, 'compositing_node_group', None)
    if comp and r.use_compositing:
        for node in comp.nodes:
            if node.type == 'R_LAYERS':
                for socket in node.outputs:
                    if socket.is_linked and not socket.name.startswith('Crypto') and socket.name not in {'Image', 'Noisy Image', 'Mist', 'Alpha', 'Depth', 'Normal', 'DiffCol', 'Diffuse Color'}:
                        warn('Unsupported compositor pass', f'{socket.name} unavailable',
                             node=node.name, fix='Use the Combined image or render the pass separately')
    for sources, kind in ((bpy.data.fonts, 'font'), (bpy.data.images, 'image')):
        for asset in sources:
            try:
                if not asset.users or asset.packed_file:
                    continue
                if kind == 'font':
                    if asset.filepath == '<builtin>':
                        continue
                    effect = 'Text can be absent or use a fallback'
                else:
                    if asset.source not in {'FILE', 'MOVIE'}:
                        continue
                    if film:
                        film.external_images = True
                    effect = 'Source texture unavailable'
                if not Path(bpy.path.abspath(asset.filepath, library=asset.library)).is_file():
                    warn('Missing '+kind, effect, asset.name, fix=f'Relink the {kind} and pack it in the blend file')
            except Exception as exc:
                warn(local_failure(exc), f'Cannot check external {kind}', asset.name, fix=f'Relink the {kind}')
    if not viewport and not sc.camera:
        raise Refusal('missing_camera', 'No active camera. Assign a scene camera before rendering.')
    try:
        try:
            atmosphere = {}

            def volume_change(node, socket, reason, replacement):
                warn(f'{node.name}.{socket}: {reason}', replacement, 'World',
                     fix='Use homogeneous coefficients or a bounded volume')

            world = translate(sc.world, target=target, materials=atmosphere, cancelled=cancelled,
                              report=volume_change, on_estimate=lambda values: warn(
                'Patterned World fog', 'Spatial variation omitted. Uniform density estimated from noise controls. ' + values, 'World',
                fix='Use a bounded volume to preserve spatial variation'), on_volume_loss=lambda reason: warn(
                reason, 'World atmosphere omitted. Surface lighting is evaluated separately.', 'World',
                fix='Use constant world scattering and absorption or a bounded volume'))
        except UnsupportedWorld:
            from .world_bake import isolated
            if not sc.world or not sc.world.node_tree or not sc.world.node_tree.get_output_node(target):
                raise
            def projected():
                if film:
                    film.camera_dependent_world = True
                warn('Window coordinates in World', 'Pinhole camera projection with edge colours extended outside the frame for lighting and reflections', 'World',
                     fix='Use directional coordinates for all lighting directions')

            previous_view = previous if viewport and dirty and not dirty.intersection({
                sc.world.original.session_uid, sc.world.node_tree.original.session_uid}) else None
            world = isolated(sc.world, root, sc.frame_current, sc.frame_subframe, cancelled,
                             scene=sc, on_window=projected, target=target, materials=atmosphere,
                             viewport=viewport, previous_view=previous_view)
            warn('Directional World', 'Cycles resampled the World at 2048 by 1024', 'World',
                 fix='Use a single environment image for direct export')
        materials = dict(world.materials)
        if world.camera_image is not None:
            image = world.camera_image
            if film and image.source == 'FILE' and not image.is_dirty:
                film.sky = image.original.session_uid, image.colorspace_settings.name
            if film and film.sky and previous and previous.sky == film.sky and film.sky[0] not in dirty:
                film.sky_warnings = previous.sky_warnings
                issues.extend(item.copy() for item in film.sky_warnings)
            else:
                start = len(issues)
                write_image(root/'camera_sky.hdr', image, warn=warn)
                if film:
                    film.sky_warnings = [item.copy() for item in issues[start:]]
            writer.images['camera_sky'] = dict(file='camera_sky.hdr', color_space='Linear Rec.709')
        if world.image is not None:
            if viewport or (film and isinstance(world.image, bpy.types.Image)):
                filename = frame_environment(world, sc, current, previous, dirty, warn)
                if film:
                    film.world.prepare(*film.environment)
                    filename = film.world.path.name
            else:
                filename = 'world.hdr'
                write_image(root/filename, world.image, warn=warn)
                preprocess_image(world.environment, root, sc.world.sun_threshold, sc.world.sun_angle)
            writer.images['world'] = dict(file=filename, color_space='Linear Rec.709')
    except Exception as exc:
        warn(local_failure(exc), 'Black world, no atmosphere', 'World',
             fix='Use a constant Background or relink the environment image')
        writer.images.pop('camera_sky', None)
        if current:
            current.world = None
        if film:
            film.sky = None
        world = translate(None)
        materials = dict(world.materials)
    if world.environment is not None:
        nodes.append(world.environment)
    if not viewport:
        if camera_node is None:
            nodes.append(camera(sc, graph, size, materials, writer, root, True, warn))
        else:
            if film.view is None:
                materials.update(optics)
            nodes.append(camera_node)
    if r.use_motion_blur:
        warn('Motion blur', 'Four equally weighted shutter samples, custom curves ignored', fix='Use a flat shutter curve')

    mixed_materials = {}

    def bind(ob, slot, attrs, *, part=None, data=None):
        mat = ob.material_slots[slot].material if 0 <= slot < len(ob.material_slots) else None
        if mat is None:
            materials['default'] = dict(inputs=dict(base_color=[.8]*3))
            return 'default'
        available = set(attrs)
        for name, buf in attrs.items():
            if name.startswith('_VORK_NUM_'):
                kind = buffers[buf]['type']
                available.add(name+'_'+('SCALAR' if kind == 'f32' else kind.upper()))
        uv0 = {name for name, buf in attrs.items() if buf == attrs.get('TEXCOORD_0')}
        closed = False
        if part is not None and not viewport and mat.use_nodes:
            if mat not in mixed_materials:
                from .materials import active_link
                from .volume import empty_volume
                output = mat.node_tree.get_output_node(target)
                mixed_materials[mat] = (output is not None and active_link(output.inputs['Surface'])
                                        and not active_link(output.inputs['Displacement'])
                                        and not empty_volume(output.inputs['Volume']))
            if mixed_materials[mat] and film and part in film.closed_parts:
                closed = film.closed_parts[part]
            elif mixed_materials[mat]:
                if data is None:
                    # Film cache hits have streams on disk, without a Blender mesh.
                    pos = buffers[attrs['POSITION']]['file']
                    idx = buffers[geometry[part]['indices']]['file']
                    data = (np.fromfile(root/pos, np.float32).reshape(-1, 3),
                            np.fromfile(root/idx, np.uint32))
                closed = closed_boundary(*data)
                if film:
                    film.closed_parts[part] = closed
        variant = mat, frozenset(available), frozenset(uv0), closed
        if variant not in bindings:
            try:
                bindings[variant] = writer.write(mat, available_attributes=available, uv0_attributes=uv0, closed=closed)
            except UnsupportedMaterial as exc:
                warn(str(exc), 'Diffuse fallback', ob.name, mat.name,
                     fix='Use a Principled BSDF or bake the unsupported input')
                materials['default'] = dict(inputs=dict(base_color=[.8]*3))
                bindings[variant] = 'default'
        binding = bindings[variant]
        if viewport:
            binding = writer.for_slot(binding, slot)
        for row in writer.reports.get(binding, {}).get('substitutions', []):
            warn(row['reason'], row['replacement'], ob.name, mat.name, row['node']+'.'+row['socket'],
                 'Bake the input to an image texture')
        return binding

    # An emitter can hide its own mesh. Inspect its collection before
    # filtering hidden geometry because disabled collections produce no children.
    def check_collections(source):
        collections = []
        if source.instance_type == 'COLLECTION':
            collections.append(source.instance_collection)
        for system in source.particle_systems:
            if system.settings.render_type == 'COLLECTION':
                collections.append(system.settings.instance_collection)
        for collection in collections:
            if collection and collection.hide_render:
                warn('Hidden instance collection', f'{collection.name} can be absent from the render graph',
                     source.name, fix='Enable rendering on the collection and exclude the source from the view layer')
    # A Blender object owns all its evaluated instances and material parts.
    # Allocating a segmentation ID per draw exhausts the 16-bit range on
    # instanced sets even when the source has only a few hundred objects.
    object_ids = {}
    color_bindings = {}

    def with_color(binding, inst):
        material = writer.materials.get(binding)
        if not material or 'object_color' not in material['inputs']:
            return binding
        colors = color_bindings.setdefault(binding, {})
        # The render graph can expose the source object's own color even
        # when the viewport graph supplies the collection override. Cycles
        # uses the outer collection instancer for Object Info Color/Alpha.
        parent = inst.parent if inst.is_instance else None
        owner = parent if parent and parent.instance_type == 'COLLECTION' else inst.object
        color = tuple(owner.color)
        if color not in colors:
            if not colors:
                material['inputs']['object_color'] = list(color)
                colors[color] = binding
            else:
                key = f'blender_material_{len(writer.materials)}'
                inputs = dict(material['inputs'], object_color=list(color))
                writer.materials[key] = dict(material, inputs=inputs)
                writer.reports[key] = writer.reports[binding]
                colors[color] = key
        return colors[color]

    # Opacity cutouts skip dielectric interface events. A separate volume
    # on the same mesh also attenuates rays through transparent surfaces.
    def draws(parts):
        for key, binding in parts:
            yield key, binding
            medium = writer.reports.get(binding, {}).get('interior')
            if medium:
                yield key, medium

    def emit(parts, matrix, inst):
        if not parts:
            return
        ob = inst.object
        child_rotation = None
        if matrix.to_3x3().is_orthogonal_axis_vectors:
            t, q, scale = matrix.decompose()
        else:
            from mathutils import Matrix
            left, scale, right = affine_factors(matrix.to_3x3())
            t = matrix.translation
            q = Matrix(left.tolist()).to_quaternion()
            inner = Matrix(right.tolist()).to_quaternion()
            child_rotation = [inner.x, inner.y, inner.z, inner.w]
        transform = dict(translation=list(t), scale=list(scale), rotation=[q.x,q.y,q.z,q.w])
        object_id = object_ids.setdefault(ob.original.as_pointer(), len(object_ids) + 1)
        for key, binding in draws(parts):
            binding = with_color(binding, inst)
            name = 'object_'+str(len(nodes))
            mesh = dict(type='mesh', name=name, geometry=key, materials=[binding], pass_index=object_id, **flags(ob))
            if writer.reports.get(binding, {}).get('holdout'):
                mesh['is_holdout'] = True
            if child_rotation is None:
                nodes.append(dict(mesh, **transform))
            else:
                mesh['rotation'] = child_rotation
                nodes.append(dict(type='node', name=name+'_parent', children=[mesh], **transform))

    def hair_geometry(ob, ps, key, instance):
        if ps.settings.type != 'HAIR':
            return None
        slot = ps.settings.material - 1
        maps = ()
        if ob.type == 'MESH' and ob.data.uv_layers and 0 <= slot < len(ob.material_slots):
            requested = shader_requirements(ob, [ob.material_slots[slot]])[2]
            maps = tuple((i, layer.name, layer.active_render)
                         for i, layer in enumerate(ob.data.uv_layers)
                         if layer.name in requested or (layer.active_render and '' in requested))
        if not current:
            return particle_paths(ob, ps, key, root, buffers, uv_maps=maps)
        # co_hair reads world coordinates. Time-dependent hair needs a new
        # sample even if Blender only marks its point cache dirty.
        source = ob.original
        ids = source.session_uid, source.data.session_uid, ps.settings.original.session_uid
        identity = (key, ids, maps, ps.name, len(ps.particles), len(ps.child_particles),
                    tuple(tuple(row) for row in ob.matrix_world))
        cached = None
        static_hair = (not ps.use_hair_dynamics and not ps.settings.animation_data
                       and not source.animation_data and not source.data.animation_data
                       and not getattr(source.data, 'shape_keys', None))
        if (not instance and previous and (updates or film)
                and (previous.frame == current.frame or static_hair)
                and not geometry_dirty.intersection(ids) and ids[2] not in dirty):
            cached = previous.hair.get(identity)
        if cached is None:
            streams, owners = {}, {}
            desc = particle_paths(ob, ps, key, root, streams, uv_maps=maps,
                                  store=(lambda data: viewport.mesh(data, previous, owners)) if viewport else None)
        else:
            desc, streams, owners = cached
            if viewport:
                viewport.preserve(owners)
        if desc and not instance:
            current.hair[identity] = desc, streams, owners
        buffers.update(streams)
        return desc

    paths = {}
    def export_object(inst, ob):
        if space and space.local_view:
            owner = inst.parent if inst.is_instance and inst.parent else ob
            if not owner.original.local_view_get(space):
                return
        if not inst.is_instance and not ob.hide_render:
            check_collections(ob)
        for ps in path_systems(inst, viewport=viewport is not None):
            path_id = (ob.original.as_pointer(), ps.as_pointer())
            if path_id not in paths:
                paths[path_id] = []
                key = 'paths_'+str(len(geometry))
                desc = hair_geometry(ob, ps, key, inst.is_instance)
                if desc:
                    geometry[key] = desc
                    paths[path_id].append((key, bind(ob, ps.settings.material-1, desc['attributes'])))
                else:
                    warn('No evaluated hair paths', 'Paths omitted', ob.name, fix='Check the particle cache')
            emit(paths[path_id], basis_matrix(4) @ inst.matrix_world, inst)
        if not inst.show_self or (not viewport and ob.hide_render):
            return
        if ob.type == 'LIGHT':
            node = light(inst, len(nodes), True, warn, target=target)
            if node:
                nodes.append(node)
            return
        if ob.type in {'CAMERA', 'EMPTY', 'ARMATURE', 'LATTICE', 'SPEAKER', 'LIGHT_PROBE'}:
            return
        gas = next((m.domain_settings for m in ob.modifiers if m.type == 'FLUID'
                    and m.domain_settings and m.domain_settings.domain_type == 'GAS'), None)
        # Blender 5.3 also exposes the tessellated mesh of a curve or
        # text object as a self-instance. to_mesh() already supplies it.
        if (inst.is_instance and ob.type == 'MESH' and inst.parent
                and inst.parent.type in {'CURVE', 'FONT', 'SURFACE'}
                and inst.parent.original == ob.original):
            return
        # The iterator recycles its temporary object between instances.
        identity = (ob.original.as_pointer(), ob.data.as_pointer() if ob.data else None, ob.type)
        # Linked objects with identical unmodified data and slot bindings share
        # extraction within a snapshot. Visibility and placement stay per node.
        static = (viewport and ob.type == 'MESH' and not inst.is_instance and
                  not ob.modifiers and not ob.data.shape_keys and not ob.data.is_editmode)
        if static:
            identity = ('linked', ob.original.data.session_uid,
                        tuple(slot.material.original.session_uid if slot.material else None
                              for slot in ob.material_slots))
        if gas or ob.type == 'VOLUME':
            key = 'density_'+str(len(geometry))
            transform = density(ob, gas, key, root, buffers, materials, warn, target=target)
            if transform is None:
                return
            if custom_range:
                warn('Eevee volume range', 'Grid uses its full domain without camera depth clipping', ob.name,
                     fix='Limit the simulation domain or use a bounded mesh fog')
            geometry[key] = dict(topology='volume', attributes=dict(density=key))
            meshes[identity] = [(key, key)]
        elif ob.type == 'CURVES':
            if identity not in meshes:
                meshes[identity] = []
                index = ob.data.attributes.get('material_index')
                slots = (array(index.data, 'value', dtype=np.int32) if index else
                         np.zeros(len(ob.data.curves), np.int32))
                for slot in np.unique(slots):
                    key = 'hair_'+str(len(geometry))
                    desc = strands(ob.data, key, root, buffers, array, slots == slot)
                    if desc:
                        geometry[key] = desc
                        meshes[identity].append((key, bind(ob, int(slot), desc['attributes'])))
        elif ob.type not in {'MESH', 'FONT', 'SURFACE', 'CURVE', 'META'}:
            warn(ob.type, 'Omitted', ob.name, fix='Convert to a mesh')
            return
        else:
            if identity not in field_specs:
                specs = shader_requirements(ob)
                if specs[-1]:
                    from . import occlusion
                    if ob.type != 'MESH' or not occlusion.affordable(ob.data, specs[-1]):
                        specs = (*specs[:-1], frozenset())
                field_specs[identity] = specs
            requirements = field_specs[identity]
            # AO is evaluated in world units. Translation cancels, but the
            # linear transform changes ray reach and the sampling frame.
            if requirements[-1]:
                from . import occlusion
                linear = occlusion.metric(inst.matrix_world)
                if film and film.exposure:
                    film.exposure.occlusion_metrics[ob.original.session_uid] = linear
            else:
                linear = None
            if linear:
                identity += (linear,)
        if identity not in meshes:
            meshes[identity] = []
            # Stable original IDs only. The evaluated object iterator recycles
            # instances and their geometry cannot be keyed by the original alone.
            source = ob.original
            cached = current and not inst.is_instance and ob.type == 'MESH'
            if cached:
                # A shader edit can change the required attributes even if
                # Blender did not flag the mesh itself as dirty.
                cache_key = (source.session_uid, source.data.session_uid, len(geometry),
                             requirements, linear)
                current.parts[cache_key] = []
                static_frame = (static and not source.data.animation_data and
                                all(not slot.material or not slot.material.animation_data
                                    for slot in ob.material_slots))
                if (previous and (film or updates or static_frame) and not geometry_dirty.intersection(cache_key[:2])
                        and cache_key in previous.parts):
                    parts = current.parts[cache_key] = previous.parts[cache_key]
                    for slot, key, desc, streams, owners in parts:
                        if viewport:
                            viewport.preserve(owners)
                        geometry[key] = desc
                        buffers.update(streams)
                        if film:
                            film.columns.update((name, previous.columns[name]) for name in streams)
                        if film and key in previous.closed_parts:
                            film.closed_parts[key] = previous.closed_parts[key]
                        meshes[identity].append((key, bind(ob, slot, desc['attributes'], part=key)))
                    emit(meshes[identity], basis_matrix(4) @ inst.matrix_world, inst)
                    return
            # The depsgraph already owns evaluated mesh data. A private copy
            # is necessary for conversions, edit data and tangent mutation.
            borrow = (ob.type == 'MESH' and ob.is_evaluated and ob.data is not None
                      and not ob.data.is_editmode and not requirements[1])
            mesh = ob.data if borrow else ob.to_mesh()
            try:
                if mesh is None:
                    warn('No evaluated mesh', f'{ob.type} has no convertible surface, omitted', ob.name,
                         fix='Check the modifier output or realize its mesh components')
                    if cached:
                        current.parts.pop(cache_key, None)
                    return
                for slot, fields, indices in triangles(mesh, ob, checkpoint, inst.matrix_world, requirements, tangents, warn):
                    key = 'part_'+str(len(geometry))
                    attrs = {}
                    aliases = {}
                    owners = {}
                    for name, values in [*fields.items(), ('indices', indices)]:
                        if id(values) not in aliases:
                            buf = aliases[id(values)] = key+name
                            kind = 'u32' if name == 'indices' else (
                                'f32' if values.ndim == 1 else 'vec'+str(values.shape[1]))
                            filename = buf+'.bin'
                            data = np.ascontiguousarray(values)
                            if viewport:
                                filename = viewport.mesh(data, previous, owners)
                            else:
                                digest = store_asset(root/filename, data, checkpoint)
                                if film:
                                    film.columns[buf] = digest
                            buffers[buf] = dict(type=kind, count=len(values), file=filename)
                        if name != 'indices':
                            attrs[name] = aliases[id(values)]
                    geometry[key] = dict(attributes=attrs, indices=key+'indices')
                    if cached:
                        streams = {buf: buffers[buf] for buf in aliases.values()}
                        current.parts[cache_key].append((slot, key, geometry[key], streams, owners))
                    binding = bind(ob, slot, attrs, part=key, data=(fields['POSITION'], indices))
                    meshes[identity].append((key, binding))
                    # Do not pin the previous material part across generator resumes.
                    del fields, indices, data, values
            finally:
                if not borrow:
                    ob.to_mesh_clear()
        matrix = basis_matrix(4) @ inst.matrix_world
        if gas or ob.type == 'VOLUME':
            matrix = matrix @ transform
        emit(meshes[identity], matrix, inst)

    # Only completed objects may publish geometry. Dictionary entries are
    # appended in stream order, so rollback needs no scene-sized copy.
    tables = (geometry, buffers, meshes, paths)
    if current:
        tables += (current.parts, current.hair)
    if film:
        tables += (film.closed_parts, film.columns)
    for inst in graph.object_instances:
        checkpoint()
        start = len(nodes)
        lengths = tuple(map(len, tables))
        name = '<unavailable instance>'
        try:
            ob = inst.object
            name = ob.name
            export_object(inst, ob)
        except Refusal:
            raise
        except Exception as exc:
            reason = local_failure(exc)
            if film and film.exposure:
                film.exposure.supported = False
            del nodes[start:]
            # Film streams use positional filenames. This object may have
            # overwritten the next survivor’s old files before it failed.
            # Rewrite subsequent geometry even if it was otherwise reusable.
            if film:
                previous = None
            for table, length in zip(tables, lengths):
                while len(table) > length:
                    table.popitem()
            warn(reason, 'Object omitted', name,
                 fix='Check the object, its modifiers and source data, or convert it to a mesh')
        else:
            if film and film.exposure:
                film.exposure.record(inst, start, nodes)

    if not geometry:
        warn('No evaluated geometry', 'Only the World is visible',
             fix='Check render visibility, simulation caches and Geometry Nodes outputs')
    if film and film.view:
        # Object addresses used by Cryptomatte include the camera slot.
        # Remove the session camera only after assigning all node names.
        nodes.remove(camera_node)
    if custom_range:
        fog = writer.fog_range
        has_world = world.environment and world.environment.get('medium')
        if has_world and fog:
            fog.enclose(sc, world.environment, nodes, geometry, buffers, root)
        if fog and fog.used:
            if film:
                film.camera_dependent_world = True
            detail = f'Mesh fog clipped to camera depths {fog.near:g} to {fog.far:g}.'
            if has_world:
                detail = (f'World fog confined to the camera frustum between depths {fog.near:g} and '
                          f'{fog.far:g}, including for shadows and reflections.')
            warn('Eevee volume range', detail, 'World', fix='Disable the Eevee custom range for full volumes')
        elif not fog and (has_world or any(row.get('medium') for row in writer.reports.values())):
            warn('Eevee volume range', 'Full volume used without a valid film depth interval', 'World',
                 fix='Render with a perspective or orthographic camera and increasing positive depths')
    doc = dict(version=2, composition=dict(space='3d'), nodes=nodes, geometry=geometry,
               buffers=buffers, materials={**materials, **writer.materials}, images=writer.images,
               programs=writer.programs, render=dict(resolution=size, duration=1,
               background='transparent' if r.film_transparent else world.background))
    layer = graph.view_layer
    if any(getattr(layer, 'use_pass_cryptomatte_'+key) for key in ('object', 'material', 'asset')):
        depth = layer.pass_cryptomatte_depth
        if depth % 2 or depth < 2 or depth > 16:
            raise Refusal('crypto_depth', 'Select an even Cryptomatte depth from 2 to 16.')
        doc['render']['cryptomatte_levels'] = depth
    checkpoint()
    if sc.world and graph.view_layer.use_pass_mist:
        mist = sc.world.mist_settings
        doc['render']['mist'] = dict(start=mist.start, depth=mist.depth, falloff=mist.falloff.lower())
    profile = path_profile(sc.cycles, warn)
    if viewport:
        viewport.write(doc, previous, profile)
    else:
        if film:
            film.share_meshes(doc)
        store_asset(root/"path.json", json.dumps(profile).encode(), checkpoint)
        store_asset(root/'shot.json', json.dumps(doc).encode(), checkpoint)
    if film:
        film.files = {root/entry['file']: film.stamp(root/entry['file'])
                      for table in (buffers, writer.images, writer.programs)
                      for entry in table.values() if 'file' in entry}
        film.warnings = [item.copy() for item in issues[camera_issue_count:]]
        for path in (root/'shot.json', root/'path.json'):
            film.files[path] = film.stamp(path)
        if film.world and 'material' in film.world.split:
            for item in film.world.split['material']['inputs'].values():
                path = root/item['image']['file']
                film.files[path] = film.stamp(path)
    if track_motion:
        record_motion()
    _previous_tangents = tangents
    return size, issues
