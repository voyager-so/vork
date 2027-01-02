# SPDX-License-Identifier: GPL-3.0-or-later
"""Remember the engine selected before the first switch to vork."""
import bpy
from bpy.app.handlers import persistent


_ENGINES = ('CYCLES', 'BLENDER_EEVEE')
_key = 'vork_scene_made_for'
_previous = {}
_picked = {}
_owner = object()


def _known(scene):
    stored = scene.original.get(_key)
    if isinstance(stored, int) and stored in (0, 1):
        return _ENGINES[stored]
    uid = scene.original.session_uid
    if scene.render.engine == 'VORK' and uid not in _picked:
        _picked[uid] = _previous.get(uid)
    return _picked.get(uid, _previous.get(uid))


def source_engine(scene, warn=None):
    if scene.render.engine != 'VORK':
        return scene.render.engine
    source = _known(scene)
    if source is None and warn:
        warn('Unknown source engine', 'Reading engine-specific settings as Cycles',
             fix='Choose Scene made for in Render Properties')
    return source or 'CYCLES'


def target(scene, warn=None):
    return 'EEVEE' if source_engine(scene, warn) == 'BLENDER_EEVEE' else 'CYCLES'


def _read(scene):
    return _ENGINES.index(_known(scene) or 'CYCLES')


def _write(scene, choice):
    scene[_key] = choice


@persistent
def _observe(scene, *unused):
    # The evaluated scene may be read during a render. Never mutate it here.
    if scene and scene.render.engine == 'VORK':
        _known(scene)
    elif scene:
        engine = scene.render.engine
        _previous[scene.original.session_uid] = engine if engine in _ENGINES else None


def _snapshot():
    for scene in bpy.data.scenes:
        _observe(scene)


@persistent
def _load(*unused):
    _previous.clear()
    _picked.clear()
    _snapshot()
    bpy.msgbus.clear_by_owner(_owner)
    bpy.msgbus.subscribe_rna(key=(bpy.types.RenderSettings, 'engine'), owner=_owner,
                             args=(), notify=_snapshot)


@persistent
def _save(*unused):
    for scene in bpy.data.scenes:
        if scene.render.engine == 'VORK' and scene.is_editable and _key not in scene and _known(scene):
            _write(scene, _read(scene))


def register():
    bpy.types.Scene.vork_scene_made_for = bpy.props.EnumProperty(
        name='Scene made for', description='Engine whose material and volume settings to interpret',
        items=[('CYCLES', 'Cycles', 'Use Cycles settings', 0),
               ('BLENDER_EEVEE', 'Eevee', 'Use Eevee settings', 1)],
        options=set(), get=_read, set=_write)
    bpy.app.handlers.load_post.append(_load)
    bpy.app.handlers.save_pre.append(_save)
    bpy.app.handlers.depsgraph_update_post.append(_observe)
    if hasattr(bpy.data, 'scenes'):
        _load()
    else:
        bpy.app.timers.register(_load)


def unregister():
    if bpy.app.timers.is_registered(_load):
        bpy.app.timers.unregister(_load)
    bpy.msgbus.clear_by_owner(_owner)
    bpy.app.handlers.depsgraph_update_post.remove(_observe)
    bpy.app.handlers.save_pre.remove(_save)
    bpy.app.handlers.load_post.remove(_load)
    _previous.clear()
    _picked.clear()
    del bpy.types.Scene.vork_scene_made_for
