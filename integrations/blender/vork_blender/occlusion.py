# SPDX-License-Identifier: GPL-3.0-or-later
"""Local, per-corner ambient visibility for evaluated meshes."""
import math

import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def request(node):
    distance = node.inputs['Distance']
    if distance.is_linked or node.inputs['Normal'].is_linked or distance.default_value <= 0:
        return None
    return distance.default_value, node.inside, node.samples


def attribute(spec):
    distance, inside, samples = spec
    import struct
    return f'_VORK_AO_{struct.pack(">f", distance).hex()}_{int(inside)}_{samples}'


def metric(matrix):
    # A = QR. Discard the orthogonal part (including reflections), keeping
    # scale and shear. Float32 matrix composition perturbs the last digits.
    r = np.linalg.qr(np.asarray(matrix.to_3x3()), mode='r')
    r *= np.where(np.diag(r) < 0, -1., 1.)[:, None]
    for col in r.T:
        size = max(abs(col))
        if size:
            col[:] = col.round(5 - math.floor(math.log10(size)))
    return tuple(map(tuple, r))


def affordable(mesh, requests):
    # Each n-gon contributes n - 2 triangles, including before triangulation.
    triangles = len(mesh.loops) - 2 * len(mesh.polygons)
    return 0 < 3 * triangles * sum(s[2] for s in requests) <= 500000


def export(mesh, matrix, fields, requests):
    # Bound synchronous Python work on high-poly meshes. The material writer
    # reports an unoccluded input for requests that have no matching field.
    if not requests or not affordable(mesh, requests):
        return
    transform = Matrix(metric(matrix))
    points = [transform @ v.co for v in mesh.vertices]
    tree = BVHTree.FromPolygons(points, [tuple(t.vertices) for t in mesh.loop_triangles], all_triangles=True)
    # Visibility at a shared edge is discontinuous. Sample inside each
    # triangle with the symmetric three-point quadrature rule and combine
    # the incident area contributions for each face corner.
    samples_at = []
    areas = np.zeros(len(mesh.loops))
    for tri in mesh.loop_triangles:
        a, b, c = (points[j] for j in tri.vertices)
        # Use the geometric hemisphere to avoid tracing into the source face.
        n = (b-a).cross(c-a)
        weight = n.length
        if not weight:
            continue
        n.normalize()
        center = (a+b+c)/3
        for j, point in zip(tri.loops, (a, b, c)):
            samples_at.append((j, point.lerp(center, .5), n, weight))
            areas[j] += weight
    for spec in sorted(requests):
        distance, inside, samples = spec
        directions = []
        for i in range(samples):
            phi = i * math.pi * (3 - math.sqrt(5))
            r = math.sqrt((i + .5) / samples)
            directions.append(Vector((r*math.cos(phi), r*math.sin(phi), math.sqrt(1-r*r))))
        blocked = np.zeros(len(mesh.loops))
        for j, p, normal, weight in samples_at:
            n = -normal if inside else normal
            origin = p + n * (max(p.length, math.sqrt(weight)) * 1e-6)
            rotation = n.to_track_quat('Z', 'Y')
            hits = sum(tree.ray_cast(origin, rotation @ d, distance)[0] is not None for d in directions)
            blocked[j] += weight * hits / samples
        np.divide(blocked, areas, out=blocked, where=areas > 0)
        fields[attribute(spec)] = (1 - blocked).astype(np.float32)
