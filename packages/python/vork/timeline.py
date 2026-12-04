"""Frame-based authoring of ordinary Vork animation layers."""
from copy import deepcopy
from fractions import Fraction
from math import hypot, isfinite
from numbers import Real
from typing import Sequence


class Timeline:
    """Use zero-based frame numbers. Exact rates such as '30000/1001' are supported."""

    def __init__(self, fps: int | float | str | Fraction):
        if isinstance(fps, bool):
            raise ValueError('fps must be a positive rate')
        try:
            self.fps = Fraction(str(fps))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError('fps must be a positive rate') from exc
        if self.fps <= 0:
            raise ValueError('fps must be a positive rate')
        self._keys: dict[tuple[str | int, ...], dict[int, object]] = {}
        self._modes: dict[tuple[str | int, ...], str] = {}

    def keyframe_insert(self, path: Sequence[str | int], value: object, *, frame: int,
                        interpolation: str = 'LINEAR') -> None:
        """Insert or replace this frame on one track. Paths use native scene segments."""
        if isinstance(path, (str, bytes)) or not path or not all(
            (isinstance(p, str) and p) or (type(p) is int and p >= 0) for p in path
        ):
            raise ValueError('expected a path of nonempty names or nonnegative indices')
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise ValueError('frame must be a nonnegative integer')
        if interpolation not in ('LINEAR', 'STEP'):
            raise ValueError('this helper supports LINEAR and STEP interpolation')
        key = tuple(path)
        if key in self._modes and self._modes[key] != interpolation:
            raise ValueError('interpolation is shared by all keys on a track')
        self._modes[key] = interpolation
        self._keys.setdefault(key, {})[frame] = deepcopy(value)

    def camera_cut(self, camera: str, *, frame: int) -> None:
        """Bind a named camera at the beginning of a frame."""
        if not isinstance(camera, str) or not camera:
            raise ValueError('expected a camera name')
        self.keyframe_insert(('render', 'camera'), camera, frame=frame, interpolation='STEP')

    def pose_keyframe_insert(self, asset: str, bone: str, data_path: str, value: Sequence[float],
                             *, frame: int, interpolation: str = 'LINEAR') -> None:
        """Set an imported joint's absolute local TRS, in asset axes. Quaternion input is WXYZ."""
        if not all(isinstance(name, str) and name for name in (asset, bone)):
            raise ValueError('expected an asset name and imported joint address')
        props = {'location': 'translation', 'rotation_quaternion': 'rotation', 'scale': 'scale'}
        if data_path not in props:
            raise ValueError('expected location, rotation_quaternion or scale')
        rotation = data_path == 'rotation_quaternion'
        if len(value) != (4 if rotation else 3) or not all(
            isinstance(n, Real) and not isinstance(n, bool) and isfinite(n) for n in value
        ):
            raise ValueError('invalid joint transform')
        xyz = [float(n) for n in value]
        if rotation:
            norm = hypot(*xyz)
            if not norm or not isfinite(norm):
                raise ValueError('invalid quaternion norm')
            w, x, y, z = xyz
            xyz = [n/norm for n in (x, y, z, w)]
        self.keyframe_insert(('nodes', asset, 'nodes', bone, props[data_path]), xyz,
                             frame=frame, interpolation=interpolation)

    def _seconds(self, frame: int) -> int | str:
        time = Fraction(frame)/self.fps
        return time.numerator if time.denominator == 1 else str(time)

    def layer(self) -> dict:
        """Return a detached layer suitable for scene['animation'] or a Session edit."""
        tracks = []
        for path, keys in self._keys.items():
            tracks.append({'path': list(path), 'interpolation': self._modes[path],
                           'keys': [[self._seconds(f), deepcopy(keys[f])] for f in sorted(keys)]})
        return {'tracks': tracks}
