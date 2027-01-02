# SPDX-License-Identifier: GPL-3.0-or-later
"""Link selection and numeric socket conversions shared by graph backends."""
from contextlib import contextmanager
import math
from typing import NamedTuple


def active_link(socket):
    if not socket.is_linked or getattr(socket, 'is_unavailable', False):
        return None
    return next((link for link in socket.links if not link.is_muted), None)


def conversion(source, destination, socket_type):
    """Return the one numeric conversion used by all three backends."""
    if source == destination:
        return 'identity'
    if source == 1 and destination == 3:
        return 'splat'
    if source == 3 and destination == 1:
        return 'mean' if socket_type == 'VECTOR' else 'luminance'
    return None


def scalar_weights(source):
    # Blender averages vector components but uses scene luminance for RGB.
    op = conversion(3, 1, source)
    return (1 / 3,) * 3 if op == 'mean' else (.2126, .7152, .0722)


def convert_constant(value, source, destination):
    width = 1 if isinstance(value, (float, int)) else 3
    desired = 3 if destination in ('RGBA', 'VECTOR', 'SHADER') else 1
    op = conversion(width, desired, source)
    if op in ('mean', 'luminance'):
        return sum(c * w for c, w in zip(value, scalar_weights(source)))
    if op == 'splat':
        return (value,) * 3
    return value


def group_socket(owner, socket):
    return next((s for s in owner.inputs if s.identifier == socket.identifier), None) if owner else None


def group_output(node):
    if node.node_tree is None:
        return None
    return next((n for n in node.node_tree.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output), None)


def muted_input(output):
    return next((link.from_socket for link in output.node.internal_links if link.to_socket == output), None)


@contextmanager
def group_input(frames, output):
    """Resolve a group boundary in its caller or callee's socket namespace.

    A group input leaves the current instance. A group output enters it.
    Keep the stack correct during recursive evaluation and on failure.
    """
    entering = output.node.type == 'GROUP'
    if not entering and not frames:
        yield None
        return
    instance = output.node if entering else frames[-1]
    owner = group_output(instance) if entering else instance
    target = group_socket(owner, output)
    if entering:
        frames.append(instance)
    else:
        frames.pop()
    try:
        yield target
    finally:
        if entering:
            frames.pop()
        else:
            frames.append(instance)


class ShaderMix(NamedTuple):
    """Blender Add and Mix Shader have two ordered closure inputs.

    A missing factor socket denotes addition. A present but unlinked factor
    uses its authored value like any other numeric input.
    """
    left: object
    right: object
    factor: object | None

    @classmethod
    def read(cls, node):
        left, right = (s for s in node.inputs if s.type == 'SHADER')
        return cls(left, right, node.inputs[0] if node.type == 'MIX_SHADER' else None)

    def weighted(self, read):
        if self.factor is None:
            return ((1., self.left), (1., self.right))
        factor = float(read(self.factor))
        if not math.isfinite(factor):
            raise ValueError(f'{self.factor.node.name}: nonfinite mix factor')
        if factor <= 0.:
            return ((1., self.left),)
        if factor >= 1.:
            return ((1., self.right),)
        return ((1.-factor, self.left), (factor, self.right))
