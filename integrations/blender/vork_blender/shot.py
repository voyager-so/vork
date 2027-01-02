# SPDX-License-Identifier: GPL-3.0-or-later
from .animation import camera_focus
from .pose import basis_matrix, rotation as pose_rotation, z_up_to_y_up as cv
from .camera import camera_optics, write_ortho_dof
from .light_graph import translate as translate_light


def camera(sc, deps, res, materials, writer, out, path_transport, wall):
    basis = basis_matrix(3)
    r = sc.render
    cam_ob = sc.camera.evaluated_get(deps); cd = cam_ob.data
    if r.pixel_aspect_x != r.pixel_aspect_y:
        wall('non-square pixel aspect', 'square pixels at the output resolution')
    q = (basis @ cam_ob.matrix_world.to_3x3()).to_quaternion()
    cam = {'type':'camera','name':'camera','translation':cv(cam_ob.matrix_world.translation), 'rotation':[q.x,q.y,q.z,q.w], 'material':'camera-optics'}
    optics = camera_optics(cd, *res)
    if cd.type == 'ORTHO': optics.update(projection='ortho', ortho_scale=cd.ortho_scale)
    elif cd.type != 'PERSP': raise ValueError(f'Unsupported camera type {cd.type}')

    camera_program = 'std/camera'
    if cd.dof.use_dof and cd.type == 'ORTHO' and not path_transport:
        wall('orthographic DOF not exported', cam_ob.name + ': Blender orthographic aperture requires the path profile')
    elif cd.dof.use_dof:
        fd, substituted = camera_focus(cam_ob, deps)
        if substituted:
            reason = 'DOF focus plane at or inside focal length' if cd.type == 'PERSP' else 'nonpositive orthographic DOF focus distance'
            wall(reason, cam_ob.name + ': omit unsupported DOF')
        else:
            optics.update(use_dof=True, focus_distance=fd, aperture_fstop=cd.dof.aperture_fstop, aperture_blades=cd.dof.aperture_blades,
                              aperture_rotation=cd.dof.aperture_rotation, aperture_ratio=cd.dof.aperture_ratio)
            if cd.type == 'ORTHO':
                camera_program = write_ortho_dof(out, writer.programs)
                for field in ('projection', 'lens', 'sensor_width', 'sensor_height'):
                    del optics[field]
    materials['camera-optics'] = dict(program=camera_program,inputs=optics)
    return cam


def light(oi, index, path_transport, wall, *, target='CYCLES'):
    basis = basis_matrix()
    obj = oi.object
    data = obj.data; kind = data.type.lower(); mw = oi.matrix_world.copy()
    if kind not in ('sun','area','point','spot'): wall('light type', kind); return None
    qq = pose_rotation(basis.to_4x4() @ mw, area=kind == 'area')
    node = {'type':'light','shape':{'area':'rectangle'}.get(kind, kind),'name':f'light_{index}_{obj.name}',
            'translation':cv(mw.translation), 'rotation':[qq.x,qq.y,qq.z,qq.w],**translate_light(data, target=target, on_substitution=lambda reason,replacement:
                wall('light graph', f'{obj.name}/{data.name}: {reason}; {replacement}'))}
    if kind == 'sun': node['angle'] = data.angle
    if kind in ('point','spot'):
        node['radius'] = data.shadow_soft_size
        node['emitter_shape'] = 'receiver_facing_disk' if data.use_soft_falloff else 'two_sided_sphere'
    if kind == 'spot': node.update(spot_size=data.spot_size, spot_blend=data.spot_blend)
    if kind == 'area':
        node.update(size=data.size*mw.to_3x3().col[0].length, size_y=(data.size_y if data.shape in ('RECTANGLE','ELLIPSE') else data.size)*mw.to_3x3().col[1].length,
                    shape='ellipse' if data.shape in ('DISK','ELLIPSE') else 'rectangle')
        if path_transport:
            node['spread'] = data.spread
    if not data.use_shadow: node['shadowed_by'] = []
    if not data.normalize: wall('unnormalized light approximation', obj.name + ': retain normalized energy; unnormalized surface radiance is not converted')
    return node
