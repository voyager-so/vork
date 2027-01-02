# SPDX-License-Identifier: GPL-3.0-or-later
"""Render occurrence selection and temporary glTF render evaluation settings."""
from contextlib import contextmanager


def direct_render_objects(layer_collection):
    result = set()

    def visit(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        result.update(obj for obj in layer.collection.objects if not obj.hide_render)
        for child in layer.children:
            visit(child)

    visit(layer_collection)
    return result


@contextmanager
def render_selection(scene):
    import bpy
    layer = bpy.context.view_layer
    selected = [(obj, obj.select_get()) for obj in layer.objects]
    active = layer.objects.active
    visible = direct_render_objects(layer.layer_collection)
    try:
        # glTF inherits selection for collection contents, not ordinary parent/child objects.
        for obj, _ in selected:
            obj.select_set(obj in visible and (obj.type != 'CAMERA' or obj == scene.camera))
        yield
    finally:
        for obj, value in selected:
            obj.select_set(value)
        layer.objects.active = active


@contextmanager
def gltf_render_settings(scene):
    import bpy
    restored = []
    hidden = []
    touched_trees = []

    def set_value(owner, name, value):
        before = getattr(owner, name)
        if before != value:
            restored.append((owner, name, before))
            setattr(owner, name, value)

    try:
        for obj in bpy.context.view_layer.objects:
            if obj.hide_get():
                hidden.append(obj)
                obj.hide_set(False)
        def show_layer(layer):
            set_value(layer, 'hide_viewport', False)
            for child in layer.children:
                show_layer(child)
        show_layer(bpy.context.view_layer.layer_collection)
        # Include off-scene collection templates: visible instancers still need their data.
        # Blender combines a metaball family before glTF selection. Filter
        # its contributors while constructing the viewport dependency graph.
        visible = direct_render_objects(bpy.context.view_layer.layer_collection) if bpy.data.metaballs else set()
        for obj in bpy.data.objects:
            excluded = obj.type == 'META' and (obj.hide_render or
                       (obj.name in scene.objects and obj not in visible))
            set_value(obj, 'hide_viewport', excluded)
            for modifier in obj.modifiers:
                set_value(modifier, 'show_viewport', modifier.show_render)
                if modifier.type in {'SUBSURF', 'MULTIRES'}:
                    set_value(modifier, 'levels', modifier.render_levels)
        # glTF reads the viewport depsgraph, where Is Viewport nodes stay True.
        # Muting them forces the default False (render) branch, and tagging the
        # node group invalidates objects whose modifiers were already viewport-on.
        for tree in bpy.data.node_groups:
            if tree.type != 'GEOMETRY':
                continue
            changed = False
            for node in tree.nodes:
                if node.bl_idname == 'GeometryNodeIsViewport' and not node.mute:
                    set_value(node, 'mute', True)
                    changed = True
            if changed:
                touched_trees.append(tree)
                tree.update_tag()
        for metaball in bpy.data.metaballs:
            set_value(metaball, 'resolution', metaball.render_resolution)
            set_value(metaball, 'update_method', 'UPDATE_ALWAYS')
        for particles in bpy.data.particles:
            set_value(particles, 'display_percentage', 100)
            if particles.type == 'HAIR' and particles.render_type == 'PATH':
                set_value(particles, 'display_step', particles.render_step)
            set_value(particles, 'child_percent', particles.rendered_child_count)
        # glTF already converts evaluated curves to meshes; its depsgraph is viewport mode.
        for curve in bpy.data.curves:
            if curve.render_resolution_u:
                for spline in curve.splines:
                    set_value(spline, 'resolution_u', curve.render_resolution_u)
            if curve.render_resolution_v:
                for spline in curve.splines:
                    set_value(spline, 'resolution_v', curve.render_resolution_v)
        for collection in bpy.data.collections:
            set_value(collection, 'hide_viewport', False)
        if scene.render.use_simplify:
            set_value(scene.render, 'simplify_subdivision', scene.render.simplify_subdivision_render)
            set_value(scene.render, 'simplify_child_particles', scene.render.simplify_child_particles_render)
        bpy.context.view_layer.update()
        yield
    finally:
        for owner, name, value in reversed(restored):
            setattr(owner, name, value)
        for tree in touched_trees:
            tree.update_tag()
        for obj in hidden:
            obj.hide_set(True)
        bpy.context.view_layer.update()


@contextmanager
def metaball_surfaces(scene, animated, on_substitution):
    """Attach each evaluated family surface to its original transform during export."""
    import bpy
    from .instances import SOURCE
    from .visibility import FLAGS

    deps = bpy.context.evaluated_depsgraph_get()
    # Particle and Geometry Nodes occurrences have their own mesh proxies.
    # Never insert an extra member into an authored or linked collection.
    sources = [obj for obj in direct_render_objects(bpy.context.view_layer.layer_collection)
               if obj.type == 'META']
    objects, meshes = [], []
    try:
        for source in sorted(sources, key=lambda obj: obj.name):
            evaluated = source.evaluated_get(deps)
            mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=deps)
            if mesh is None:
                continue
            meshes.append(mesh)
            if not mesh.polygons:
                continue  # Only the basis object of a family carries its surface.
            proxy = bpy.data.objects.new(source.name + ' surface', mesh)
            objects.append(proxy)
            for index, slot in enumerate(evaluated.material_slots):
                if slot.link == 'OBJECT':
                    proxy.material_slots[index].link = 'OBJECT'
                    proxy.material_slots[index].material = slot.material
            proxy.parent = source
            proxy[SOURCE] = source.name
            proxy.hide_render = source.hide_render
            for flag in (*FLAGS, 'visible_volume_scatter'):
                setattr(proxy, flag, getattr(evaluated, flag))
            scene.collection.objects.link(proxy)
            if animated:
                on_substitution('metaball surface snapshot', source.name + ': shape sampled at the export frame')
        bpy.context.view_layer.update()
        yield
    finally:
        bpy.data.batch_remove(ids=objects + meshes)
