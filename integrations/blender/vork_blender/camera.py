# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender camera sensor fit as vork's horizontal|vertical `fit`."""

from pathlib import Path
from shutil import copyfile


def write_ortho_dof(directory, programs):
    key = 'blender-ortho-dof'
    filename = 'ortho_dof.slang'
    copyfile(Path(__file__).with_name(filename), directory / filename)
    programs[key] = {'file': filename}
    return key


def camera_fit(data, width, height):
    """vork camera fields for Blender's sensor_fit at this image size (pixel aspect applied).

    AUTO spans the longer image axis with sensor_width: horizontal in landscape,
    vertical with sensor_height = sensor_width in portrait.
    """
    if data.sensor_fit != 'AUTO':
        return {'fit': data.sensor_fit.lower()}
    if width >= height:
        return {'fit': 'horizontal'}
    return {'fit': 'vertical', 'sensor_height': data.sensor_width}


def camera_optics(data, width, height):
    optics = dict(clip_start=data.clip_start, clip_end=data.clip_end, lens=data.lens,
                  sensor_width=data.sensor_width, sensor_height=data.sensor_height,
                  shift=[data.shift_x, data.shift_y])
    optics.update(camera_fit(data, width, height))
    return optics


def film_size(r):
    return [max(1, n*r.resolution_percentage//100) for n in (r.resolution_x, r.resolution_y)]


def film_corners(scene):
    """Exported square-pixel frame at unit depth, clockwise from upper right."""
    from mathutils import Vector
    cam, r = scene.camera.data, scene.render
    width, height = film_size(r)
    optics = camera_optics(cam, width, height)
    aspect = width / height
    horizontal = optics['fit'] == 'horizontal'
    span = aspect if horizontal else 1.
    sensor = optics['sensor_width' if horizontal else 'sensor_height']
    scale = cam.ortho_scale if cam.type == 'ORTHO' else sensor / cam.lens
    return [Vector(((u*aspect/span + cam.shift_x)*scale,
                    (v/span + cam.shift_y)*scale, -1.))
            for u, v in ((.5, .5), (.5, -.5), (-.5, -.5), (-.5, .5))]
