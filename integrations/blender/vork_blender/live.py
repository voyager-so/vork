# SPDX-License-Identifier: GPL-3.0-or-later
"""Latest-view scheduling and binary session transport. No Blender objects."""
from hashlib import blake2b
import tempfile
from pathlib import Path
import json
import queue
import subprocess
import threading
import time
import weakref

from . import bridge, runtime, transfer


class MeshBuffer:
    def __init__(self, data):
        with tempfile.NamedTemporaryFile(prefix='vork-buffer-', suffix='.bin', delete=False) as file:
            self.name = file.name
            weakref.finalize(self, Path(self.name).unlink, missing_ok=True)
            file.write(data)


class Directory:
    """May outlive the snapshot that exported an HDR or a texture."""
    def __init__(self):
        directory = tempfile.TemporaryDirectory(prefix='vork-view-')
        self.name = directory.name
        weakref.finalize(self, directory.cleanup)


class Snapshot:
    """Keep immutable mesh files alive while any submitted scene uses them."""
    def __init__(self):
        self.directory = Directory()
        self.name = self.directory.name
        self.buffers = {}
        self.document = None
        self.profile = None
        self.payload = None
        self.parts = {}
        self.hair = {}
        self.world = None
        self.direction = None
        self.assets = {}
        self.images = {}
        self.plain = {}

    def write(self, document, previous=None, profile=None):
        if profile and profile['secondary']:
            self.profile = profile
            (Path(self.name)/'path.json').write_text(json.dumps(profile), encoding='utf-8')
        # Images and shader sources may change in place under identical names.
        # Compare only documents whose entire external state is immutable.
        owned = {asset.name for asset in self.buffers.values()}
        if (not document.get('images') and not document.get('programs') and
                all(item.get('file') in owned for item in document['buffers'].values())):
            self.document = document
        # Make the document independent of the per-generation export directory.
        for table in ('images', 'programs', 'buffers'):
            for item in document.get(table, {}).values():
                if 'file' in item:
                    path = Path(item['file'])
                    if table == 'programs' and not path.is_absolute():
                        key = path.name, blake2b((Path(self.name)/path).read_bytes()).digest()
                        owner = previous.assets.get(key) if previous else None
                        self.assets[key] = owner or self.directory
                        path = Path(self.assets[key].name)/path
                    item['file'] = str(Path(self.name)/path)
        self.payload = document

    def preliminary(self):
        if not self.plain:
            return None
        # Per-object inputs can give one program several material records.
        # Replace all its users before omitting its source.
        materials = self.payload['materials'].copy()
        for key, row in materials.items():
            program = row.get('program')
            if isinstance(program, str) and program in self.plain:
                plain = self.plain[program]
                color = row.get('inputs', {}).get('object_color')
                if color is not None:
                    tint = [max(0., c)/max(1., *color[:3]) for c in color[:3]]
                    plain = dict(plain, inputs=dict(plain['inputs'], base_color=tint))
                materials[key] = plain
        doc = dict(self.payload, materials=materials,
                    programs={k: v for k, v in self.payload['programs'].items() if k not in self.plain})

        # The scene reader fingerprints even unreferenced files. Only drop
        # material images absent from every remaining binding.
        if doc.get('images'):
            images = doc.pop('images')
            used = set()
            def collect(value):
                if isinstance(value, str):
                    if value in images:
                        used.add(value)
                elif isinstance(value, dict):
                    for item in value.values():
                        collect(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        collect(item)
            for key in ('materials', 'nodes', 'programs', 'render'):
                collect(doc.get(key))
            doc['images'] = {k: v for k, v in images.items() if k in used}
        return doc

    def unchanged(self, previous):
        return (previous is not None and self.profile == previous.profile
                and self.document is not None and self.document == previous.document)

    def preserve(self, files):
        # Retain only buffer owners for the geometry that survived the edit.
        for key, asset in files.items():
            self.buffers[key] = asset

    def mesh(self, values, previous, owners=None):
        data = memoryview(values).cast('B')
        key = blake2b(data, digest_size=32).digest()
        asset = self.buffers.get(key)
        if asset is None and previous is not None:
            asset = previous.buffers.get(key)
        if asset is None:
            asset = MeshBuffer(data)
        self.buffers[key] = asset
        if owners is not None:
            owners[key] = asset
        return asset.name


def read_reply(stream, slots=None):
    line = stream.readline()
    if not line:
        raise EOFError('vork session exited')
    reply = json.loads(line)
    pixels = reply.get('result', {}).get('pixels')
    if pixels:
        stride = {'rgba8': 4, 'rgba32f': 16}[pixels['format']]
        size = pixels['width'] * pixels['height'] * stride
        shared = pixels.get('shared')
        if shared:
            slot = slots[shared['name']]
            if pixels['bytes'] or shared['bytes'] != size or size > slot.capacity:
                raise ValueError('Unexpected shared picture size')
            data = slot.mapping[:size]
        else:
            if pixels['bytes'] != size:
                raise ValueError('Unexpected viewport pixel format')
            data = stream.read(size)
        if len(data) != size:
            raise EOFError('Incomplete viewport picture')
        reply['picture'] = pixels['width'], pixels['height'], data
    return reply


class Session:
    def __init__(self, budget, locate=runtime.locate):
        self.changed = threading.Event()
        self.submitted = threading.Event()
        self.latest = self.output = None
        self.closed = False
        self.budget = budget
        self.phase = ""
        self.locate = locate
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, scene, view, size, samples, denoise, display=None):
        self.latest = (scene, view, size, samples, denoise, display)
        self.submitted.set()
        self.changed.set()

    def close(self):
        self.closed = True
        self.latest = None
        self.submitted.set()
        self.changed.set()

    def run(self):
        while self.submitted.wait():
            self.submitted.clear()
            if self.closed:
                return
            self.attempt = self.latest
            try:
                cmd = [self.locate(), 'session']
                if self.budget:
                    cmd.extend(['--gpu-memory-mib', str(self.budget)])
                with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      start_new_session=True, creationflags=runtime.FLAGS) as child:
                    try:
                        self.drive(child)
                    finally:
                        self.shutdown(child)
                return
            except Exception as exc:
                if self.closed:
                    return
                self.phase = ''
                self.output = (self.attempt, str(exc), None)
                # A correction can arrive while an older installation fails.
                # Keep it queued without retrying the failed request itself.
                self.submitted.clear()
                if self.closed:
                    return
                if self.latest is not self.attempt:
                    print('vork: previous viewport request failed:', exc)
                    self.submitted.set()

    @staticmethod
    def shutdown(child):
        # Let the renderer drop its immutable asset copies off Blender's thread.
        if child.poll() is None:
            try:
                child.stdin.write(b'{"op":"close"}\n')
                child.stdin.flush()
                child.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                bridge.stop_tree(child)

    def drive(self, child):
        replies = queue.SimpleQueue()
        slots = {}
        self.phase = 'Connecting'
        child.stdin.write(b'{"op":"hello","id":0}\n')
        child.stdin.flush()
        features = set(read_reply(child.stdout)['features'])
        required = {'progressive', 'supersedes', 'view', 'rgba8'}
        if not required <= features:
            raise RuntimeError('Missing session features: '+', '.join(sorted(required-features)))
        progress = 'progress' in features
        share = 'shared_rgba32f' in features
        revision = None

        def receive():
            try:
                while True:
                    replies.put(read_reply(child.stdout, slots))
                    self.changed.set()
            except Exception as exc:
                replies.put(exc)
                self.changed.set()

        threading.Thread(target=receive, daemon=True).start()
        serial = 0

        def send(op, **fields):
            nonlocal serial
            serial += 1
            child.stdin.write(json.dumps(dict(op=op, id=serial, **fields)).encode()+b'\n')
            child.stdin.flush()
            return serial

        current = installed = active = previous = None
        preliminary = False
        first_open = True
        count = 0
        batch_limit = 1
        while not self.closed:
            self.changed.clear()
            latest = self.latest
            if latest is None:
                return
            # Commit each started installation to one coarse picture. An
            # edit arriving during open is picked up once that render starts.
            if latest is not current and not (active and opening):
                current = latest
                scene, view, size, limit, denoise, display = current
                previous, count, coarse = None, 0, True
                navigating = installed is scene and pending[1] != view
                fast = navigating and denoise and display and 'rgba32f' in features
            while not replies.empty():
                reply = replies.get()
                if isinstance(reply, Exception):
                    raise reply
                if reply['id'] != active:
                    continue  # superseded, including a picture that won the race
                if reply.get('event') == 'progress':
                    if reply.get('elapsed_ms', 0) >= 500:
                        self.phase = str(reply.get('stage') or reply.get('phase', 'Preparing'))
                    continue
                self.phase = ''
                active = None
                if not reply['ok']:
                    if not preliminary:
                        raise bridge.render_error(reply)
                    # An approximation may fail validation on its own. Report
                    # that error, then install the original scene independently.
                    print('vork: preliminary picture failed:', bridge.render_error(reply), flush=True)
                    installed = previous = None
                    preliminary = False
                    count, coarse = 0, True
                    continue
                if opening:
                    installed = pending[0]
                    revision = reply['revision']
                elif moving or pending[0] is scene:
                    if not moving and pending is current:
                        previous = reply['id']
                        count = reply['result']['samples']
                        # Keep the next non-interruptible edit wait near one
                        # interactive frame, even on slow software adapters.
                        elapsed = max(.001, time.monotonic()-submitted_at)
                        batch_limit = max(1, min(8, int(batch*.05/elapsed)))
                    status = 'Moving' if moving or pending is not current else f'{count}/{limit} samples'
                    warnings = reply.get('warnings') or reply['result'].get('warnings')
                    if warnings:
                        warning = warnings[0]
                        status += ' · ' + str(warning.get('code', warning) if isinstance(warning, dict) else warning)[:120]
                    picture = reply['picture']
                    if reply['result']['pixels']['format'] == 'rgba32f':
                        w, h, data = picture
                        pixels = transfer.display(data, pending[5])
                        if filtered_motion:
                            pixels = transfer.filter_motion(pixels, w, h)
                        picture = w, h, pixels
                    elif display:
                        status += ' · rgba32f unavailable'
                    if moving:
                        # Start the quiet interval at delivery. Measuring it from
                        # submission can start a full exposure during a drag.
                        settle = time.monotonic() + .14
                    if preliminary:
                        # Reopen the untouched document. Neither the revision
                        # nor the sample history belongs to the full scene.
                        status = 'Preliminary · plain materials'
                        installed = previous = None
                        count, coarse = 0, True
                        preliminary = False
                    self.output = (pending, status, picture)
            # Finish one coarse frame even when mouse events arrive faster
            # than renders. Coalesce their cameras for the following frame.
            if active and (opening or moving or pending is current or installed is not scene):
                self.changed.wait()
                continue
            self.attempt = current
            if installed is not scene:
                self.phase = 'Preparing scene'
                if scene.world:
                    self.phase = 'Preparing environment'
                    scene.world.prepare(*scene.environment)
                    self.phase = ''
                    if self.closed:
                        continue
                # Only a new session has no installed material programs.
                # Keep the normal edit and navigation paths incremental.
                plain = scene.preliminary() if first_open else None
                first_open = False
                preliminary = plain is not None
                options = dict(progress=True) if progress else {}
                changes = None
                if installed and 'update' in features:
                    changes = list(transfer.replacements(installed.payload, scene.payload))
                if changes is None or any(not path for path, _ in changes):
                    active = send('open', document=plain or scene.payload, **options)
                else:
                    active = send('update', revision=revision, replace=changes, **options)
                pending, opening = current, True
                continue
            if count >= limit:
                self.changed.wait()
                continue
            delay = 0 if coarse else settle - time.monotonic()
            if not coarse and delay > 0:
                self.changed.wait(delay)
                continue
            moving = coarse
            coarse = False
            batch = min(limit-count, max(1, min(count, batch_limit)))
            filtered_motion = moving and fast
            if filtered_motion or preliminary:
                batch = min(limit, 4)
            args = dict(out=dict(reply='rgba8', denoise=bool(denoise and not filtered_motion)),
                        set=dict(samples=batch))
            if previous is None:
                profile = str(Path(scene.name)/'path.json') if scene.profile else 'std/path'
                args.update(view=view, profile=profile, sample_budget=batch if moving else limit)
                scale = 4 if preliminary else 3 if denoise else 2
                args['set']['resolution'] = [max(1, n//scale) for n in size] if moving else size
            else:
                args['continue_from'] = previous
            if progress:
                args['progress'] = True
            if display and 'rgba32f' in features:
                args['out']['reply'] = 'rgba32f'
                # A replacement can race the previous delivery. Use the pipe
                # until that reply has been drained before reusing its slot.
                if share and not active:
                    capacity = size[0]*size[1]*16
                    slot = next(iter(slots.values()), None)
                    if slot is None or slot.capacity < capacity:
                        slots.clear()
                        try:
                            slot = transfer.Slot(capacity)
                            slots[slot.name] = slot
                        except (ImportError, OSError) as exc:
                            share = False
                            print('vork: using pixel pipe:', exc)
                    if share:
                        args['out']['shared'] = slot.descriptor()
            if active:
                args['supersedes'] = active
            submitted_at = time.monotonic()
            active = send('render', **args)
            pending, opening = current, False
