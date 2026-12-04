"""Pose authoring math. Coordinates and lengths share the caller's space and unit."""
from math import hypot, isfinite, sqrt
from typing import NamedTuple, Sequence


class TwoBoneSolution(NamedTuple):
    elbow: tuple[float, float, float]
    tip: tuple[float, float, float]
    reachable: bool


def _direction(v):
    length = hypot(*v)
    return tuple(x/length for x in v)


def _project(v, axis):
    dot = sum(a*b for a, b in zip(v, axis))
    return tuple(a-dot*b for a, b in zip(v, axis))


def solve_two_bone(root: Sequence[float], target: Sequence[float], pole: Sequence[float],
                   *, upper: float, lower: float, previous_bend: Sequence[float] | None = None) -> TwoBoneSolution:
    """Place the elbow toward a pole point. A prior bend direction resolves a collinear pole.

    The returned tip is the nearest reachable point on the target ray. Segment lengths
    stay fixed. At a coincident target, the pole supplies the initial direction of a
    fully folded limb; an unequal-length limb uses +X for its undefined target ray.
    """
    vectors = (root, target, pole) if previous_bend is None else (root, target, pole, previous_bend)
    for v in vectors:
        if len(v) != 3 or not all(isfinite(x) for x in v):
            raise ValueError('expected a finite 3D vector')
    if not all(isfinite(x) and x > 0 for x in (upper, lower)):
        raise ValueError('segment lengths must be positive and finite')
    delta = tuple(t-r for t, r in zip(target, root))
    toward_pole = tuple(p-r for p, r in zip(pole, root))
    distance = hypot(*delta)
    radius = min(max(distance, abs(upper-lower)), upper+lower)
    if radius == 0:
        hint = toward_pole
        if not any(hint):
            hint = previous_bend if previous_bend is not None and any(previous_bend) else (0, 1, 0)
        elbow = tuple(r+upper*b for r, b in zip(root, _direction(hint)))
        return TwoBoneSolution(elbow, tuple(root), True)
    axis = _direction(delta) if distance else (1,0,0)
    lateral = _project(toward_pole, axis)
    if hypot(*lateral) <= 1e-8*max(upper, lower, hypot(*toward_pole)):
        lateral = _project(previous_bend, axis) if previous_bend is not None else (0,0,0)
        if hypot(*lateral) < 1e-8:
            index = min(range(3), key=lambda i: abs(axis[i]))
            lateral = _project(tuple(float(i == index) for i in range(3)), axis)
    bend = _direction(lateral)
    along = (upper*upper - lower*lower + radius*radius)/(2*radius)
    off = sqrt(max(0., upper*upper-along*along))
    elbow = tuple(root[i]+along*axis[i]+off*bend[i] for i in range(3))
    tip = tuple(root[i]+radius*axis[i] for i in range(3))
    return TwoBoneSolution(elbow, tip, abs(upper-lower) <= distance <= upper+lower)
