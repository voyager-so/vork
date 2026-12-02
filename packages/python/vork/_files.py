import json
from importlib.resources import files


def matches_path(path, offset, pattern):
    return len(path) >= offset + len(pattern) and all(
        segment is None or path[offset + index] == segment
        for index, segment in enumerate(pattern)
    )


def keyed_value(node, path):
    offset = 0
    for prefix in node['keyPrefixes']:
        pattern = prefix['path']
        while matches_path(path, offset, pattern):
            offset += len(pattern)
            if not prefix['repeat']:
                break
    for entry in node['keyValues']:
        for pattern in entry['paths']:
            if len(path) == offset + len(pattern) and matches_path(path, offset, pattern):
                return entry['value']
    return None


def resource_slots(scene, graph=None):
    """Find the distinct mutable file slots described by the SDK resource graph."""
    if graph is None:
        graph = json.loads(files(__package__).joinpath('_resource_slots.json').read_text())
    slots = {}

    def walk(value, node, parent=None, key=None):
        if node.get('file') and isinstance(value, str) and parent is not None:
            slots[(id(parent), key)] = (parent, key)
        if 'ref' in node:
            walk(value, graph['defs'][node['ref']], parent, key)
        for branch in node.get('branches', []):
            walk(value, branch, parent, key)
        if isinstance(value, dict):
            if 'keyValues' in node and isinstance(value.get('keys'), list) and isinstance(value.get('path'), list):
                target = keyed_value(node, value['path'])
                if target is not None:
                    for pair in value['keys']:
                        if isinstance(pair, list) and len(pair) >= 2:
                            walk(pair[1], target, pair, 1)
            for field, child in node.get('properties', {}).items():
                if field in value:
                    walk(value[field], child, value, field)
            if 'values' in node:
                for field, child in value.items():
                    walk(child, node['values'], value, field)
        elif isinstance(value, (list, tuple)) and 'items' in node:
            for index, child in enumerate(value):
                walk(child, node['items'], value, index)

    walk(scene, graph['root'])
    return list(slots.values())
