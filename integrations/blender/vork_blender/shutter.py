# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect rigid poses without re-evaluating a simulation or retaining Blender handles."""
import json
from .material_export import store_asset
from .pose import basis_matrix
from .shot import camera
from .visibility import flags


def appearance(inst):
    obj = inst.object
    return (inst.show_self, obj.hide_render, flags(obj), tuple(obj.color),
            obj.data.original.session_uid if obj.data else None)


def continuous(obj):
    # World-space poses alone cannot distinguish a step on a moving parent
    # from continuous motion. Inspect the source before composing transforms.
    animation = obj.original.animation_data
    if not animation:
        return True
    if animation.drivers or animation.nla_tracks:
        return False
    if not animation.action:
        return True
    for layer in animation.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if bag.slot_handle != animation.action_slot_handle:
                    continue
                for curve in bag.fcurves:
                    if curve.modifiers or any(k.interpolation == 'CONSTANT' for k in curve.keyframe_points):
                        return False
    return True


class Exposure:
    """The first snapshot owns the streams. Later poses may change placement only."""

    def __init__(self):
        self.objects = {}
        self.occlusion_metrics = {}
        self.poses = []
        self.supported = True

    def record(self, instance, start, nodes):
        if not self.supported:
            return
        obj = instance.object
        uid = obj.original.session_uid
        if (instance.is_instance or uid in self.objects or obj.type == 'VOLUME' or obj.particle_systems
                or any(m.type == 'FLUID' for m in obj.modifiers)):
            self.supported = False
            return
        self.objects[uid] = (start, len(nodes), tuple(map(tuple, instance.matrix_world)),
                             appearance(instance))

    def begin(self, graph, film):
        if (not self.supported or film.camera_dependent_world or film.hair
                or not graph.scene_eval.camera or graph.scene_eval.camera.data.type != 'PERSP'):
            return False
        if not continuous(graph.scene_eval.camera.data) or not all(continuous(obj) for obj in graph.objects):
            return False
        self.path = film.directory/'shot.json'
        self.doc = json.loads(self.path.read_text())
        self.size = film.size
        self.camera_id = graph.scene_eval.camera.original.session_uid
        self.optics = self.doc['materials']['camera-optics']
        if self.optics['program'] != 'std/camera':
            return False
        self.poses.append({})
        return True

    def sample(self, graph):
        sc = graph.scene_eval
        if not sc.camera or sc.camera.original.session_uid != self.camera_id:
            return False
        for update in graph.updates:
            kind = update.id.bl_rna.identifier
            if kind == 'Action':
                continue
            if kind != 'Object' or not update.is_updated_transform or update.is_updated_geometry:
                return False
        if sc.camera.data.type != 'PERSP':
            return False
        materials, warnings = {}, []
        cam = camera(sc, graph, self.size, materials, None, None, True, lambda *args: warnings.append(args))
        if warnings:
            return False
        inputs = materials['camera-optics']['inputs']
        previous = self.optics['inputs']
        if inputs.keys() != previous.keys() or any(inputs[k] != previous[k] for k in inputs if k != 'focus_distance'):
            return False
        pose = {('nodes', 'camera', k): cam[k] for k in ('translation', 'rotation')}
        if 'focus_distance' in inputs:
            pose['materials', 'camera-optics', 'inputs', 'focus_distance'] = inputs['focus_distance']
        seen = set()
        for inst in graph.object_instances:
            ob = inst.object
            uid = ob.original.session_uid
            if inst.is_instance or uid in seen or uid not in self.objects:
                return False
            seen.add(uid)
            start, end, original, state = self.objects[uid]
            if state != appearance(inst):
                return False
            if start == end or tuple(map(tuple, inst.matrix_world)) == original:
                continue
            if uid in self.occlusion_metrics:
                from . import occlusion
                if occlusion.metric(inst.matrix_world) != self.occlusion_metrics[uid]:
                    return False
            matrix = basis_matrix(4) @ inst.matrix_world
            if not matrix.to_3x3().is_orthogonal_axis_vectors:
                return False
            t, q, scale = matrix.decompose()
            for node in self.doc['nodes'][start:end]:
                if node['type'] != 'mesh' or any(a*b <= 0 for a, b in zip(scale, node['scale'])):
                    return False
                name = node['name']
                pose['nodes', name, 'translation'] = list(t)
                pose['nodes', name, 'rotation'] = [q.x, q.y, q.z, q.w]
                pose['nodes', name, 'scale'] = list(scale)
        if len(seen) != len(self.objects):
            return False
        self.poses.append(pose)
        return True

    def publish(self, film, count):
        """A late nonrigid change drains earlier poses individually, before any new export."""
        nodes = {n['name']: n for n in self.doc['nodes']}

        def target(path):
            return nodes[path[1]] if path[0] == 'nodes' else self.optics['inputs']
        keys = sorted(set().union(*self.poses))
        base = {k: target(k)[k[-1]] for k in keys}

        def write():
            store_asset(self.path, json.dumps(self.doc).encode())
            film.files[self.path] = film.stamp(self.path)

        if len(self.poses) == count:
            tracks = []
            for key in keys:
                values = [pose.get(key, base[key]) for pose in self.poses]
                if any(v != values[0] for v in values):
                    tracks.append(dict(path=list(key), keys=[[(i+.5)/count, v] for i, v in enumerate(values)]))
            if tracks:
                # Frame one closes a unit exposure. Its nominal pose is the
                # last shutter sample, also used by Blender's depth pass.
                self.doc['render'].update(fps=1, duration=2, motion_blur=dict(shutter=1, position='end'))
                self.doc['animation'] = [dict(tracks=tracks)]
                write()
            yield 1, int(bool(tracks))
            return

        for i, pose in enumerate(self.poses):
            if i:
                for key in keys:
                    target(key)[key[-1]] = pose.get(key, base[key])
                write()
            yield count, 0
