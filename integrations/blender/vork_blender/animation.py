# SPDX-License-Identifier: GPL-3.0-or-later
import struct


def camera_focus(obj, deps, projection=None):
    """Return source focus distance and whether it is outside aperture support."""
    data = obj.data
    distance = data.dof.focus_distance
    if data.dof.focus_object is not None:
        focus = data.dof.focus_object.evaluated_get(deps).matrix_world.translation
        axis = obj.matrix_world.to_3x3().normalized().col[2]
        distance = abs((focus-obj.matrix_world.translation).dot(axis))
    # Match the renderer's f32 millimetre conversion and native input precision.
    f32 = lambda value: struct.unpack('<f', struct.pack('<f', value))[0]
    focal_length = 0. if (projection or data.type) == 'ORTHO' else f32(f32(data.lens) * f32(.001))
    return float(distance), f32(distance) <= focal_length
