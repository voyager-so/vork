# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's legacy add-on entry point. Plain Python utilities can import without bpy."""
bl_info = {
    'name': 'vork',
    'author': 'vork contributors',
    'version': (0, 0, 0),  # build.py stamps a literal for Blender discovery
    'blender': (5, 2, 0),
    'category': 'Render',
    'description': 'Render evaluated frames with an installed vork session',
}


def register():
    from . import engine
    engine.register()


def unregister():
    from . import engine
    engine.unregister()
