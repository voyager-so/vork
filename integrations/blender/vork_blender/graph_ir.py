# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in typed records from the material compiler's existing socket traversal.

The ordinary Slang path skips graph recording. A data backend can consume
the entire graph or use the same compile's Slang result. IDs are tuple indices.
"""
from .materials import Compiler, active_link, width
from .numeric_nodes import Instruction
from .sockets import conversion


class GraphCompiler(Compiler):
    graph = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ids = {}
        self._outputs = {}
        self._args = []
        self._result = None
        self._unsupported = False

    def report(self, node, socket, reason, replacement):
        # These approximations are explicit in the trial instruction set.
        # Preserve their diagnostics for both backends.
        if (getattr(node, 'type', None), socket) not in (
                ('BSDF_GLOSSY', 'BSDF'), ('BSDF_DIFFUSE', 'Roughness')):
            self._unsupported = True
        super().report(node, socket, reason, replacement)

    def _emit(self, op, kind, inputs=(), payload=None):
        if None in inputs:
            return None
        instruction = Instruction(op, kind, tuple(inputs), payload)
        return self._ids.setdefault(instruction, len(self._ids))

    def _field(self, socket):
        key = self.frame_key(self.frames, socket)
        field = self.numeric_fields.get(key)
        if field is None:
            fields = self.preview_constants.get(key)
            if not fields or fields[0] not in self.inputs:
                return None
            field = fields[0]
        kind = {'BOOLEAN': 'scalar', 'VALUE': 'scalar', 'RGBA': 'color', 'VECTOR': 'vector'}.get(socket.type)
        return self._emit('input', kind, payload=field) if kind else None

    def _convert(self, value, source, desired, target):
        if value is None:
            return None
        op = conversion(width(source), desired, source.type)
        if op == 'identity':
            return value
        if op is None:
            return None
        kind = 'scalar' if desired == 1 else 'vector' if target.type == 'VECTOR' else 'color'
        return self._emit(op, kind, (value,))

    def input(self, socket, desired=None):
        expression = super().input(socket, desired)
        link = active_link(socket)
        if link is None:
            source, value = socket, self._field(socket)
        else:
            source = link.from_socket
            value = self._outputs.get(self.frame_key(self.frames, source))
        self._args.append(self._convert(value, source, desired or width(socket), socket))
        return expression

    def record(self, op, kind, payload=None, order=None):
        args = self._args
        if order is not None:
            if len(order) != len(args):
                return
            args = [args[i] for i in order]
        self._result = self._emit(op, kind, args, payload)

    def lower(self, node, socket):
        previous = self._args, self._result
        self._args, self._result = [], None
        try:
            result = super().lower(node, socket)
            value = self._result
            if node.mute or node.type in ('GROUP', 'GROUP_INPUT'):
                if len(self._args) == 1 and socket.type != 'SHADER':
                    value = self._args[0]
            elif node.type == 'REROUTE':
                link = active_link(node.inputs[0])
                if link:
                    value = self._outputs.get(self.frame_key(self.frames, link.from_socket))
            elif node.type in ('VALUE', 'RGB'):
                value = self._field(socket)
            self._outputs[self.frame_key(self.frames, socket)] = value
            return result
        finally:
            self._args, self._result = previous

    def shader_output(self, socket):
        result = super().shader_output(socket)
        value = self._outputs.get(self.frame_key(self.frames, socket))
        if value is not None and socket.type != 'SHADER':
            color = self._convert(value, socket, 3, socket)
            value = self._emit('unit_emission', 'closure', (color,))
        self._args.append(value)
        self._root = value
        return result

    def compile(self):
        self.graph = None
        self._root = None
        result = super().compile()
        if self._root is not None and self._root == len(self._ids) - 1 and not self._unsupported:
            self.graph = tuple(self._ids)
        return result
