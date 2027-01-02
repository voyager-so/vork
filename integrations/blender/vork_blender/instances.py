# SPDX-License-Identifier: GPL-3.0-or-later
"""Materialize evaluated particle and Geometry Nodes occurrences for glTF export.

Blender's glTF selection filter treats particle templates as ordinary children,
so templates in hidden collections are dropped even when their emitter renders.
glTF export also leaves Geometry Nodes instances off by default and skips
non-mesh carriers (such as CURVES, GREASEPENCIL and POINTCLOUD) whose Geometry
Nodes modifiers produce mesh geometry. Collection instancers are already
handled by glTF with inherited selection for their direct members.
"""
from contextlib import contextmanager

SOURCE = '_vork_instance_source'
_PERSISTENT_ID_SENTINEL = (1 << 31) - 1
_NONMESH_GLTF_TYPES = frozenset({'CURVE', 'SURFACE', 'META', 'FONT'})
_GN_ONLY_TYPES = frozenset({'CURVES', 'GREASEPENCIL', 'POINTCLOUD'})


def _persistent_id(instance):
    return tuple(value for value in instance.persistent_id if value != _PERSISTENT_ID_SENTINEL)


def _collection_member_depths(collection, depth=1, seen=None):
    if seen is None:
        seen = set()
    depths = {}
    if collection is None:
        return depths
    key = (collection.as_pointer(), depth)
    if key in seen:
        return depths
    seen.add(key)
    for obj in collection.objects:
        if obj.hide_render:
            continue
        depths.setdefault(obj, set()).add(depth)
        if obj.type == 'EMPTY' and obj.instance_type == 'COLLECTION' and obj.instance_collection is not None:
            for nested_obj, nested_depths in _collection_member_depths(obj.instance_collection, depth + 1, seen).items():
                depths.setdefault(nested_obj, set()).update(nested_depths)
    for child in collection.children:
        for nested_obj, nested_depths in _collection_member_depths(child, depth, seen).items():
            depths.setdefault(nested_obj, set()).update(nested_depths)
    return depths


@contextmanager
def geometry_node_occurrences(scene, *, animated=False, apply_modifiers=True, on_substitution=None):
    """Materialize Geometry Nodes mesh outputs omitted by default glTF export.

    Call inside gltf_render_settings and before particle_occurrences /
    render_selection. Yields (count, parent_objects).
    """
    if not apply_modifiers:
        yield 0, set()
        return
    import bpy
    from .render_geometry import direct_render_objects
    from .visibility import FLAGS
    ray_flags = (*FLAGS, 'visible_volume_scatter')
    visible = direct_render_objects(bpy.context.view_layer.layer_collection)
    objects, meshes = [], {}
    try:
        deps = bpy.context.evaluated_depsgraph_get()
        member_depths = {}
        nonmesh_member_pids = set()
        if any(obj.type == 'EMPTY' and obj.instance_type == 'COLLECTION' for obj in visible):
            for instance in deps.object_instances:
                if (instance.is_instance and instance.parent is not None
                        and instance.parent.original in visible
                        and instance.parent.original.instance_type == 'COLLECTION'
                        and instance.object.type in _NONMESH_GLTF_TYPES):
                    nonmesh_member_pids.add((instance.parent.original, instance.object.original, _persistent_id(instance)))
        occurrences = []
        materialized_parents = set()
        for instance in deps.object_instances:
            if (not instance.is_instance or not instance.show_self
                    or instance.particle_system is not None or instance.parent is None):
                continue
            parent = instance.parent.original
            if parent not in visible or instance.object.type != 'MESH':
                continue
            data = instance.object.data
            if data is None or len(data.polygons) == 0:
                continue
            orig = instance.object.original
            if parent.instance_type == 'NONE':
                if parent.type == 'MESH' or parent.type in _GN_ONLY_TYPES:
                    include = True
                elif parent.type in _NONMESH_GLTF_TYPES:
                    # Single-element persistent_id is the realized mesh already
                    # exported by glTF via to_mesh(); deeper IDs are GN instances.
                    include = len(_persistent_id(instance)) > 1
                else:
                    include = False
            elif parent.instance_type == 'COLLECTION':
                if orig.type in _GN_ONLY_TYPES:
                    include = True
                elif orig.type in _NONMESH_GLTF_TYPES:
                    pid = _persistent_id(instance)
                    include = not (len(pid) >= 2 and pid[0] == 0
                                   and (parent, orig, pid[1:]) in nonmesh_member_pids)
                elif orig.type == 'MESH':
                    depths = member_depths.get(parent)
                    if depths is None:
                        depths = _collection_member_depths(parent.instance_collection)
                        member_depths[parent] = depths
                    include = len(_persistent_id(instance)) not in depths.get(orig, ())
                else:
                    include = False
            else:
                include = False
            if not include:
                continue
            slot_key = tuple(
                (slot.link, slot.material.original.as_pointer() if slot.material else None)
                for slot in instance.object.material_slots
            )
            key = (data.as_pointer(), slot_key)
            if key not in meshes:
                mesh = data.copy()
                for index, material in enumerate(mesh.materials):
                    if material is not None and material.is_evaluated:
                        mesh.materials[index] = material.original
                for index, slot in enumerate(instance.object.material_slots):
                    if slot.link == 'OBJECT' and index < len(mesh.materials):
                        mesh.materials[index] = slot.material.original if slot.material else None
                meshes[key] = mesh
            source_name = orig.name if (orig != parent and orig.type == 'MESH') else ''
            label = orig.name if orig != parent else parent.name
            visibility = {flag: getattr(instance.object, flag) and getattr(instance.parent, flag)
                          for flag in ray_flags}
            occurrences.append((label, source_name, key, instance.matrix_world.copy(), visibility, parent))
            materialized_parents.add(parent)
            if orig.type in _GN_ONLY_TYPES:
                materialized_parents.add(orig)
        if not occurrences:
            yield 0, set()
            return
        if animated and on_substitution is not None:
            names = sorted({parent.name for _, _, _, _, _, parent in occurrences})
            on_substitution('geometry nodes instances snapshot',
                            ', '.join(names) + ': current-frame mesh/instance snapshot retained')
        for label, source_name, key, transform, visibility, _ in occurrences:
            obj = bpy.data.objects.new(label + ' occurrence', meshes[key])
            objects.append(obj)
            obj[SOURCE] = source_name
            for flag, value in visibility.items():
                setattr(obj, flag, value)
            scene.collection.objects.link(obj)
            obj.matrix_world = transform
        bpy.context.view_layer.update()
        yield len(objects), materialized_parents
    finally:
        if objects:
            bpy.data.batch_remove(ids=objects)
        if meshes:
            bpy.data.batch_remove(ids=list(meshes.values()))
        bpy.context.view_layer.update()


@contextmanager
def particle_occurrences(scene, *, animated=False):
    import bpy
    from .render_geometry import direct_render_objects
    from .visibility import FLAGS
    ray_flags = (*FLAGS, 'visible_volume_scatter')
    visible = direct_render_objects(bpy.context.view_layer.layer_collection)
    emitters = {obj for obj in bpy.data.objects if any(
        modifier.type == 'PARTICLE_SYSTEM' and modifier.show_render
        and modifier.particle_system.settings.render_type in {'OBJECT', 'COLLECTION'}
        for modifier in obj.modifiers)}
    if not emitters:
        yield 0
        return
    objects, meshes, modifiers, hidden_emitters = [], {}, [], []
    try:
        deps = bpy.context.evaluated_depsgraph_get()
        active_emitters = emitters & visible
        active_emitters.update(i.object.original for i in deps.object_instances
                              if i.is_instance and i.parent and i.parent.original in visible
                              and i.object.original in emitters)
        if animated and active_emitters:
            raise ValueError('Particle instance animation cannot be exported; export one evaluated frame')
        # Copy iterator-owned transforms before changing the dependency graph.
        occurrences = [(i.object.original, i.matrix_world.copy(),
                        {flag: getattr(i.object, flag) and getattr(i.parent, flag) for flag in ray_flags}) for i in deps.object_instances
                       if i.is_instance and i.parent and i.parent.original in visible
                       and i.particle_system is not None
                       and i.particle_system.settings.render_type in {'OBJECT', 'COLLECTION'}
                       and i.object.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'} and i.show_self]
        if not occurrences:
            yield 0
            return
        for source, _, _ in occurrences:
            key = source.as_pointer()
            if key not in meshes:
                evaluated = source.evaluated_get(deps)
                mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=deps)
                meshes[key] = mesh
                # A new object inherits only the mesh slots. Resolve source
                # object overrides once on this template's shared snapshot.
                for index, slot in enumerate(evaluated.material_slots):
                    if slot.link == 'OBJECT':
                        mesh.materials[index] = slot.material.original if slot.material else None
        for source, transform, visibility in occurrences:
            key = source.as_pointer()
            obj = bpy.data.objects.new(source.name + ' occurrence', meshes[key])
            objects.append(obj)
            obj[SOURCE] = source.name
            for flag, value in visibility.items():
                setattr(obj, flag, value)
            scene.collection.objects.link(obj)
            obj.matrix_world = transform
        for emitter in emitters:
            for modifier in emitter.modifiers:
                if modifier.type == 'PARTICLE_SYSTEM':
                    modifiers.append((modifier, modifier.show_viewport, modifier.show_render))
                    modifier.show_viewport = modifier.show_render = False
            if not emitter.show_instancer_for_render:
                hidden_emitters.append((emitter, emitter.data, emitter.hide_render))
                # Collection occurrences inherit visibility from their instancer,
                # so hide_render alone cannot suppress the carrier there.
                emitter.data = bpy.data.meshes.new('particle carrier')
                emitter.hide_render = True
        bpy.context.view_layer.update()
        yield len(objects)
    finally:
        if objects:
            bpy.data.batch_remove(ids=objects)
        if meshes:
            bpy.data.batch_remove(ids=list(meshes.values()))
        for modifier, viewport, render in modifiers:
            modifier.show_viewport, modifier.show_render = viewport, render
        for emitter, data, hidden in hidden_emitters:
            empty = emitter.data
            emitter.data, emitter.hide_render = data, hidden
            bpy.data.meshes.remove(empty)
        bpy.context.view_layer.update()
