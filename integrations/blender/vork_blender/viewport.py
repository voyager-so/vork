# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path
import weakref
import textwrap
import os

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.presets import draw_texture_2d

from .evaluated import snapshot
from .live import Session, Snapshot
from .pose import basis_matrix


def camera(context):
    region = context.region_data
    world = basis_matrix(4) @ region.view_matrix.inverted()
    q = world.to_quaternion()
    p = region.window_matrix
    aspect = p[1][1] / p[0][0]
    view = dict(translation=list(world.translation), rotation=[q.x, q.y, q.z, q.w],
                fit='vertical')
    if region.is_perspective:
        view.update(lens=12*p[1][1], sensor_height=24,
                    shift=[p[0][2]*aspect/2, p[1][2]/2])
    else:
        view.update(projection='ortho', ortho_scale=2/p[1][1],
                    shift=[-p[0][3]*aspect/2, -p[1][3]/2])
    space = context.space_data
    clip = space.camera.data if region.view_perspective == 'CAMERA' and space.camera else space
    if not region.is_perspective and region.view_perspective != 'CAMERA':
        # Blender's free orthographic region straddles the view origin.
        # Map both NDC depth endpoints to distances along camera -Z, then
        # place the ray origin one positive near distance behind the slab.
        near, far = sorted((p[2][3] + z) / p[2][2] for z in (-1, 1))
        origin = world.translation + world.col[2].xyz * (clip.clip_start - near)
        view.update(translation=list(origin), clip_start=clip.clip_start,
                    clip_end=clip.clip_start + far - near)
    else:
        view.update(clip_start=clip.clip_start, clip_end=clip.clip_end)
    return view


_views = weakref.WeakValueDictionary()


def draw_details(panel, context):
    if context.engine != 'VORK' or context.space_data.shading.type != 'RENDERED':
        return
    layout = panel.layout
    layout.prop(context.scene, 'vork_viewport_denoising')
    layout.prop(context.scene.cycles, 'preview_samples', text='Viewport Samples')
    owner = _views.get(context.area.as_pointer())
    if owner and not owner.worker.closed:
        column = layout.column(align=True)
        for message in (owner.phase, owner.status):
            for line in textwrap.wrap(message, width=44):
                column.label(text=line)
        if owner.warning:
            layout.operator('vork.check')


class Viewport:
    def __init__(self, area, budget):
        _views[area.as_pointer()] = self
        self.warning = ''
        self.worker = Session(budget)
        self.scene = self.key = self.texture = self.seen = None
        self.preliminary = False
        self.status = 'Preparing scene'
        self.phase = ''
        ref = weakref.ref(self)

        def poll():
            owner = ref()
            if owner is None or owner.worker.closed:
                return None
            if owner.worker.output is not owner.seen or owner.phase != owner.worker.phase:
                try:
                    area.tag_redraw()
                except ReferenceError:
                    owner.close()
                    return None
            return 1/120

        bpy.app.timers.register(poll)

    def close(self):
        self.worker.close()

    def update(self, graph, space):
        try:
            scene = Snapshot()
            _, issues = snapshot(graph, Path(scene.name), viewport=scene, previous=self.scene, space=space)
            self.warning = issues[0]['reason'] if issues else ''
            if scene.unchanged(self.scene):
                return
            self.scene = scene
            self.status = 'Preparing scene'
        except Exception as exc:
            self.scene = None
            self.status = str(exc)

    def draw(self, context, graph):
        size = context.region.width, context.region.height
        if min(size) < 1:
            return
        if self.scene:
            cycles = graph.scene_eval.cycles
            scene = graph.scene_eval
            view = scene.view_settings
            config = os.getenv('OCIO') or str(Path(bpy.utils.resource_path('LOCAL'))/'datafiles/colormanagement/config.ocio')
            display = (config, scene.display_settings.display_device, view.view_transform,
                       view.look, view.exposure, view.gamma)
            key = (self.scene, camera(context), size, cycles.preview_samples or 1024,
                   scene.vork_viewport_denoising, display)
            if self.key != key:
                self.key = key
                self.worker.submit(*key)
        result = self.worker.output
        if result is not self.seen:
            self.seen = result
            if self.scene and result and (result[2] or result[0][0] is self.scene):
                _, status, picture = result
                self.status = status + (' · '+self.warning if self.warning else '')
                if picture:
                    self.preliminary = status.startswith('Preliminary')
                    w, h, pixels = picture
                    values = pixels
                    if isinstance(pixels, bytes):
                        values = np.frombuffer(pixels, dtype=np.uint8).astype(np.float32)
                        values *= 1.0/255
                    buf = gpu.types.Buffer('FLOAT', len(values), values)
                    self.texture = gpu.types.GPUTexture((w, h), format='RGBA8', data=buf)
        if self.texture:
            draw_texture_2d(self.texture, (0, size[1]), size[0], -size[1])
        blf.position(0, 30, 50, 0)
        self.phase = self.worker.phase
        line, _, detail = (self.phase or self.status).partition(' · ')
        if detail:
            line += ' · !'
        if self.preliminary:
            line = 'Preliminary · '+line if not line.startswith('Preliminary') else line
        blf.size(0, 11)
        blf.draw(0, 'vork · '+(line if len(line) <= 38 else line[:37]+'…'))
