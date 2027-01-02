# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from .bridge import workspace
import math
import numpy as np
import json
import traceback
from time import perf_counter
from . import bridge, runtime, passes
from .install_ui import Install
from .evaluated import FilmFrame, snapshot
from .shutter import Exposure


CODES = {
    'Hidden instance collection': 'hidden_instance_collection',
    'Missing image': 'missing_image', 'Missing font': 'missing_font',
    'Unsupported pass': 'unsupported_pass', 'Unsupported compositor pass': 'compositor_pass',
    'Layer material override': 'layer_material_override', 'No evaluated geometry': 'empty_geometry',
    'Render region': 'render_region', 'Mantaflow fire': 'mantaflow_fire',
    'Cryptomatte IDs': 'cryptomatte_ids', 'Motion blur passes': 'motion_blur_passes',
    'Volume approximation': 'volume_approximation', 'Motion blur': 'motion_blur',
    'Missing gas grid': 'missing_gas_grid', 'Unchanged evaluated frame': 'unchanged_frame',
}


def write_check(root, issues):
    for item in issues:
        item.setdefault('code', CODES.get(item['reason'], 'translation_warning'))
    report = json.dumps(issues, indent=2)
    temporary = root/'check.tmp'
    temporary.write_text(report)
    temporary.replace(root/'check.json')
    print('VORK_CHECK', report)


def check(graph, root, *, film=None, previous=None, track_motion=False, cancelled=lambda: False):
    try:
        size, issues = snapshot(graph, root, film=film, previous=previous, track_motion=track_motion, cancelled=cancelled)
    except bridge.Cancelled:
        raise
    except Exception as exc:
        write_check(root, [dict(code=getattr(exc, 'code', 'export_error'), object='', material='', node='',
                                reason=str(exc), effect='Render failed', alternative='Resolve the reported export error')])
        raise
    if not film or not film.exposure:
        write_check(root, issues)
    return size, issues


class Check(bpy.types.Operator):
    bl_idname = 'vork.check'
    bl_label = 'Check vork scene'

    def execute(self, context):
        try:
            with workspace() as root:
                _, issues = check(context.evaluated_depsgraph_get(), root)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'WARNING' if issues else 'INFO'}, f"{len(issues)} issues in {root/'check.json'}")
        return {'FINISHED'}


def frame_seed(cycles, frame):
    """Choose once per frame, before sampling the shutter."""
    if not cycles.use_animated_seed:
        return cycles.seed
    return (cycles.seed + frame * 0x9E3779B9) & 0x7fffffff


class Vork(bpy.types.RenderEngine):
    bl_idname = 'VORK'
    bl_label = 'vork'
    bl_use_preview = False
    bl_use_eevee_viewport = True
    bl_use_postprocess = True

    _viewport = None

    def view_update(self, context, depsgraph):
        if self._viewport is None:
            from .viewport import Viewport
            self._viewport = Viewport(context.area, depsgraph.scene_eval.vork_gpu_memory_mib)
        self._viewport.update(depsgraph, context.space_data)

    def view_draw(self, context, depsgraph):
        if self._viewport is None:
            self.view_update(context, depsgraph)
        self._viewport.draw(context, depsgraph)

    def __del__(self):
        if self._viewport is not None:
            self._viewport.close()

    def update_render_passes(self, scene, view_layer):
        self.register_pass(scene, view_layer, 'Combined', 4, 'RGBA', 'COLOR')
        for _, name, labels, kind, _, _ in passes.requested(view_layer, scene):
            self.register_pass(scene, view_layer, name, len(labels), labels, kind)

    def _exposures(self, graph, root, times, combine):
        previous = getattr(self, '_film', None)
        self._film = None
        count = len(times)
        shutter = count > 1
        evaluating = perf_counter()
        def advance(i):
            t = times[i]
            self.frame_set(math.floor(t), t-math.floor(t))
        if shutter:
            if previous:
                previous.observe(graph)
            advance(0)
        i = 0
        while i < count:
            if self.test_break():
                return
            self.update_stats('vork', 'Exporting scene')
            started = perf_counter()
            film = FilmFrame(graph, root, animation=self.is_animation and not shutter)
            if i == 0 and combine:
                film.exposure = Exposure()
            size, issues = check(graph, root, film=film, previous=previous,
                                 track_motion=not shutter, cancelled=self.test_break)
            self._film = previous = film
            exposure, film.exposure = film.exposure, None
            if exposure and exposure.begin(graph, film):
                for j in range(1, count):
                    if self.test_break():
                        return
                    advance(j)
                    if not exposure.sample(graph):
                        break
                    film.observe(graph)
                for requests, at in exposure.publish(film, count):
                    if requests == 1:
                        for issue in issues:
                            if issue['reason'] == 'Motion blur':
                                issue['effect'] = 'One exposure with four evaluated poses, custom curves ignored'
                    if i == 0:
                        write_check(root, issues)
                    yield requests, at, size, issues, evaluating, started
                    if requests == 1:
                        return
                    i += 1
                    evaluating = started = perf_counter()
                # The first incompatible pose is already current.
                continue
            if exposure:
                write_check(root, issues)
            yield count, 0, size, issues, evaluating, started
            i += 1
            evaluating = perf_counter()
            if i < count:
                advance(i)

    def render(self, depsgraph):
        try:
            with workspace() as root:
                self.update_stats('vork', 'Checking renderer and device')
                runtime.preflight(self.test_break)
                scene = depsgraph.scene_eval
                budget = scene.vork_gpu_memory_mib
                frame, sub = scene.frame_current, scene.frame_subframe
                r = scene.render
                shutter = r.motion_blur_shutter if r.use_motion_blur else 0
                count = 4 if shutter else 1
                start = {'START': 0, 'CENTER': -.5, 'END': -1}[r.motion_blur_position]
                times = [frame + sub + shutter*(start+(i+.5)/count) for i in range(count)]
                samples = count * math.ceil(scene.cycles.samples/count)
                options = dict(samples=samples, denoise=scene.cycles.use_denoising, seed=frame_seed(scene.cycles, frame))
                extra = passes.requested(depsgraph.view_layer, scene)
                # Blender 5.2 can return empty load_from_file tiles, including
                # after switching engines. Explicit pass writes preserve the pixels.
                read_passes = bool(extra or r.use_border or bpy.app.version < (5, 3, 0))
                if read_passes:
                    options['channels'] = list(dict.fromkeys(item[4] for item in extra))
                result = None
                auxiliary = {}
                accumulated = None
                complete = False
                try:
                    # MAX_RENDER_SAMPLES in vork-limits applies per worker request.
                    # Depth uses the nominal camera. Mist and Noisy Image integrate
                    # over the shutter. Other passes need the last pose separately.
                    combine = (shutter and samples <= 4096
                               and all(item[4] in {'depth', 'mist', 'noisy_image'} for item in extra))
                    exposures = self._exposures(depsgraph, root, times, combine)
                    for i, (count, at, size, issues, evaluating, started) in enumerate(exposures):
                        if self.test_break():
                            return
                        film = self._film
                        options['samples'] = math.ceil(samples/count)
                        exported = perf_counter()
                        if i == 0:
                            for item in issues:
                                source = ' / '.join(item[k] for k in ('object', 'material', 'node') if item[k])
                                self.report({'WARNING'}, ' · '.join(filter(None, (
                                    source, item['reason'], item['effect'], item['alternative']))))
                            x, y = 0, 0
                            width, height = size
                            if r.use_border:
                                x, y = int(width*r.border_min_x), int(height*r.border_min_y)
                                width = int(width*r.border_max_x)-x
                                height = int(height*r.border_max_y)-y
                                if min(width, height) <= 0:
                                    raise ValueError('Empty render region. Enlarge the region or disable it.')
                            result = self.begin_result(0, 0, width, height, layer=depsgraph.view_layer.name)
                            # Only a completed still can surrender its graph.
                            # Later instances can share mesh identities, and
                            # shutter reset and animation still use the graph.
                            if not shutter and not self.is_animation:
                                if r.use_persistent_data:
                                    for obj in depsgraph.objects:
                                        if obj.type == 'MESH' and obj.is_evaluated:
                                            obj.cache_release()
                                else:
                                    self.free_blender_memory()
                        try:
                            submitted = perf_counter()
                            self.update_stats('vork', f'Rendering {i+1} of {count}')
                            def progress(event):
                                stage = event.get('stage') or event.get('phase') or 'Rendering'
                                seconds = event.get('elapsed_ms', 0)/1000
                                status = f'{stage} · {seconds:.0f}s'
                                for key in ('pipelines', 'jobs'):
                                    total = event.get(key+'_total', 0)
                                    done = event.get(key+'_done', 0)
                                    if total and done < total:
                                        status += f' · {done}/{total} {key}'
                                        self.update_progress((i+done/total)/count)
                                        break
                                self.update_stats('vork', status)
                            request = dict(options, _generation=None if shutter else film.generation, _view=film.view, _at=at)
                            path = bridge.render(root, request, self.test_break, progress, budget)
                            rendered = perf_counter()
                        except bridge.Cancelled:
                            return
                        except Exception as exc:
                            issues.append(dict(code='session_error', object='', material='', node='', reason=str(exc),
                                               effect='Render failed', alternative='Check the scene and worker.log'))
                            write_check(root, issues)
                            raise
                        self.update_progress((i+1)/count)
                        layer = result.layers[0]
                        if read_passes:
                            for name, values in passes.read(path, size, extra, self.get_result(), layer.name):
                                if self.test_break():
                                    return
                                region = values[y:y+height, x:x+width]
                                if count > 1 and name in ('Noisy Image', 'Mist'):
                                    if name not in auxiliary:
                                        auxiliary[name] = region.copy()
                                    else:
                                        auxiliary[name] += region
                                    if i+1 != count:
                                        continue
                                    region = auxiliary[name]/count
                                layer.passes[name].rect.foreach_set(region.ravel())
                        else:
                            layer.load_from_file(str(path))
                        if self.test_break():
                            return
                        pixels = np.empty(width*height*4, dtype=np.float32)
                        layer.passes['Combined'].rect.foreach_get(pixels)
                        pixels = pixels.reshape(-1, 4)
                        print('VORK_TIMING', json.dumps(dict(frame=frame, shutter_eval_s=started-evaluating if shutter else 0,
                              export_s=exported-started,
                              session_s=rendered-submitted, readback_s=perf_counter()-rendered)), flush=True)
                        if count > 1:
                            accumulated = pixels if accumulated is None else accumulated + pixels
                    if self.test_break():
                        return
                    if count > 1:
                        pixels = accumulated/count
                        layer.passes['Combined'].rect.foreach_set(pixels.ravel())
                    reason = None
                    if not np.isfinite(pixels).all():
                        reason = 'Nonfinite Combined pass'
                    elif not pixels[:, 3].any():
                        reason = 'Empty alpha channel'
                    elif not np.any(pixels[:, :3] > 0):
                        reason = 'Black Combined pass'
                    if reason:
                        issues.append(dict(code='output_warning', object='', material='', node='', reason=reason,
                                           effect='Result may be empty', alternative='Check camera, visibility and lighting in Cycles'))
                        write_check(root, issues)
                        self.report({'WARNING'}, reason)
                    complete = True
                finally:
                    try:
                        if shutter:
                            self.frame_set(frame, sub)
                            if complete:
                                self._film.observe(depsgraph)
                    finally:
                        if not complete:
                            self._film = None
                        if result is not None:
                            self.end_result(result, cancel=not complete)
        except bridge.Cancelled:
            return
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))


class VORK_PT_render(bpy.types.Panel):
    bl_label = 'vork'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'

    @classmethod
    def poll(cls, context):
        return context.engine == 'VORK'

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.use_property_split = True
        layout.prop(scene, 'vork_scene_made_for')
        layout.prop(scene.cycles, 'samples')
        layout.prop(scene, 'vork_gpu_memory_mib')
        layout.prop(scene.cycles, 'use_denoising')
        layout.prop(scene.render, 'film_transparent')
        layout.prop(scene.render, 'use_motion_blur')
        if scene.render.use_motion_blur:
            layout.prop(scene.render, 'motion_blur_position')
            layout.prop(scene.render, 'motion_blur_shutter')
        for prop, name, *_ in passes.PASSES:
            layout.prop(context.view_layer, prop, text='Diffuse Color' if name == 'DiffCol' else name)
        for domain in ('object', 'material', 'asset'):
            layout.prop(context.view_layer, 'use_pass_cryptomatte_'+domain, text='Cryptomatte '+domain.title())
        layout.operator('vork.check')
        if not runtime.PRIVATE.exists():
            layout.operator_context = 'INVOKE_DEFAULT'
            layout.operator('vork.install')


_panels = []
_shader_panels = {
    'CYCLES_MATERIAL_PT_surface', 'CYCLES_MATERIAL_PT_volume',
    'CYCLES_WORLD_PT_surface', 'CYCLES_WORLD_PT_volume',
}


def register():
    from . import scene_origin
    scene_origin.register()
    if not bpy.app.background:
        from .viewport import draw_details
        bpy.types.VIEW3D_PT_shading.append(draw_details)
    bpy.types.Scene.vork_viewport_denoising = bpy.props.BoolProperty(
        name='Viewport Denoising', default=True,
        description='Filter moving previews and denoise the accumulated picture while idle')
    bpy.types.Scene.vork_gpu_memory_mib = bpy.props.IntProperty(
        name='GPU budget (MiB)', min=0, default=0,
        description='Zero uses available GPU headroom. Driver and third-party allocations can exceed this budget')
    bpy.utils.register_class(Vork)
    bpy.utils.register_class(Install)
    bpy.utils.register_class(Check)
    bpy.utils.register_class(VORK_PT_render)
    for panel in bpy.types.Panel.__subclasses__():
        engines = getattr(panel, 'COMPAT_ENGINES', set())
        if ('BLENDER_RENDER' in engines or panel.__name__ in _shader_panels) and 'VORK' not in engines:
            # Cycles panels share a set on their base class.
            _panels.append((panel, panel.__dict__.get('COMPAT_ENGINES')))
            panel.COMPAT_ENGINES = engines | {'VORK'}


def unregister():
    from . import scene_origin
    scene_origin.unregister()
    if not bpy.app.background:
        from .viewport import draw_details
        bpy.types.VIEW3D_PT_shading.remove(draw_details)
    for panel, original in _panels:
        if original is None:
            del panel.COMPAT_ENGINES
        else:
            panel.COMPAT_ENGINES = original
    _panels.clear()
    bpy.utils.unregister_class(VORK_PT_render)
    bpy.utils.unregister_class(Check)
    bpy.utils.unregister_class(Install)
    bpy.utils.unregister_class(Vork)
    del bpy.types.Scene.vork_viewport_denoising
    del bpy.types.Scene.vork_gpu_memory_mib
