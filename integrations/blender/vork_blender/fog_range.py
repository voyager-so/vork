# SPDX-License-Identifier: GPL-3.0-or-later
"""Eevee's custom volume interval is measured along the camera's local -Z."""
from dataclasses import dataclass
import numpy as np
from .camera import film_corners
from .pose import basis_matrix


@dataclass
class FogRange:
    near: float
    far: float
    eye: object
    rotation: object
    used: bool = False

    @classmethod
    def camera(cls, scene):
        settings = scene.eevee
        if not settings.use_volume_custom_range:
            return None
        near, far = settings.volumetric_start, settings.volumetric_end
        cam = scene.camera
        if not cam or cam.data.type not in ('ORTHO', 'PERSP') or not (0 < near < far):
            return None
        pose = basis_matrix(4) @ cam.matrix_world
        return cls(near, far, pose.translation, pose.to_quaternion().to_matrix())

    def mesh(self, inputs):
        """Clip the medium at evaluation, preserving its actual mesh boundary."""
        self.used = True
        from .volume import medium_program
        return medium_program(clipped=True), dict(inputs, direction=list(-self.rotation.col[2]), eye=list(self.eye),
                            start_depth=self.near, end_depth=self.far)

    def enclose(self, scene, environment, nodes, geometry, buffers, root):
        """Bound World fog by the eight corners of Eevee's visible volume."""
        from .material_export import store_asset
        cam = scene.camera.data
        points = []
        for depth in (self.near, self.far):
            for corner in film_corners(scene):
                if cam.type == 'PERSP':
                    corner *= -depth / corner.z
                else:
                    corner.z = -depth
                points.append(corner)
        # Upper right, lower right, lower left, upper left on each plane.
        faces = [(0, 3, 2, 1), (4, 5, 6, 7)]
        for a in range(4):
            b = (a+1) % 4
            faces.append((a, b, b+4, a+4))
        indices = [v for a, b, c, d in faces for v in (a, b, c, a, c, d)]
        for key, kind, data in [('fog_points', 'vec3', np.array(points, np.float32)),
                                ('fog_indices', 'u32', np.array(indices, np.uint32))]:
            store_asset(root/(key+'.bin'), data)
            buffers[key] = dict(type=kind, count=len(data), file=key+'.bin')
        geometry['fog_bounds'] = dict(attributes={'POSITION': 'fog_points'}, indices='fog_indices')
        q = self.rotation.to_quaternion()
        nodes.append(dict(type='mesh', name='fog_bounds', geometry='fog_bounds',
                          materials=[environment.pop('medium')], translation=list(self.eye),
                          rotation=[q.x, q.y, q.z, q.w]))
        self.used = True
