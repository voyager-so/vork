# SPDX-License-Identifier: GPL-3.0-or-later
"""One idle-expiring session per user workspace. Only JSON crosses the pipe."""
from contextlib import contextmanager
import hashlib
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import queue
import signal
import stat
import subprocess
import sys
import threading
import time


class Cancelled(Exception):
    pass


@contextmanager
def workspace():
    root = Path(os.getenv('VORK_BLENDER_CACHE', '~/.cache/vork-blender')).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Cannot lock vork cache. Finish the other render or choose another VORK_BLENDER_CACHE.') from exc
        yield root


def endpoint(root, executable, budget):
    identity = budget, os.getenv('VORK_GPU'), str(root), str(executable), executable.stat().st_mtime_ns, Path(__file__).stat().st_mtime_ns
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
    if os.name == 'nt':
        return r'\\.\pipe\vork-' + key
    name = key + '.sock'
    # sockaddr_un.sun_path holds 104 bytes on macOS, including the NUL.
    # The identity still includes the full workspace when only the socket moves.
    if len(os.fsencode(root / name)) < 104:
        return str(root / name)
    directory = Path('/tmp') / f'vork-blender-{os.geteuid()}'
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise RuntimeError(f'Cannot use {directory} for private sockets. Choose a shorter VORK_BLENDER_CACHE.')
    return str(directory / name)


def receive(listener, clients):
    try:
        clients.put(listener.accept())
    except OSError as exc:
        clients.put(exc)


def exchange(worker, root, options, replies):
    try:
        channels = options.pop('channels', None)
        extra = dict(channels=['color', *channels], exr_codec='none') if channels is not None else {}
        if view := options.pop('_view', None):
            extra['view'] = view
        # A restarted worker or an intervening export must open the files.
        generation = options.pop('_generation', None)
        requests = []
        if generation is None or generation != getattr(worker, 'generation', None):
            requests.append(dict(op='open', scene=str(root/'shot.json')))
        worker.generation = None
        requests.append(dict(op='render', out=str(root/'frame-%06d.exr'),
                             at=options.pop('_at', 0), profile=str(root/'path.json'), set=options, **extra))
        for request in requests:
            request['progress'] = True
            print(json.dumps(request), file=worker.stdin, flush=True)
            while True:
                reply = json.loads(worker.stdout.readline())
                if reply.get('event') != 'progress':
                    break
                replies.put(reply)
            reply['finished'] = request['op'] == 'render' or not reply['ok']
            if request['op'] == 'render' and reply['ok']:
                worker.generation = generation
            replies.put(reply)
            if not reply['ok']:
                return
    except Exception as exc:
        replies.put(exc)


def stop_tree(worker):
    if worker.poll() is None:
        # vork may supervise another process that owns the GPU.
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(worker.pid), '/T', '/F'], check=True)
        else:
            os.killpg(worker.pid, signal.SIGKILL)
    worker.wait()


def run_helper(command, cancelled, *, timeout=None, **kwargs):
    """Wait for a probe or World bake without losing Blender's Esc signal."""
    if cancelled():
        raise Cancelled()
    deadline = time.monotonic() + timeout if timeout else None
    with subprocess.Popen(command, start_new_session=True,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), **kwargs) as process:
        try:
            while process.poll() is None:
                if cancelled():
                    raise Cancelled()
                if deadline is not None and time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    process.wait(timeout=.05)
                except subprocess.TimeoutExpired:
                    continue
            return process.returncode
        finally:
            if process.poll() is None:
                stop_tree(process)


def serve(root, executable, address, budget):
    if os.name != 'nt':
        Path(address).unlink(missing_ok=True)
    command = [executable, 'session']
    if budget:
        command.extend(['--gpu-memory-mib', str(budget)])
    with Listener(address) as listener, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding='utf-8', start_new_session=True) as worker:
        clients = queue.Queue()
        client = None
        try:
            while True:
                try:
                    # Only one request can own the workspace. Avoid leaving
                    # another pending pipe accept while cancelling this one.
                    threading.Thread(target=receive, args=(listener, clients), daemon=True).start()
                    incoming = clients.get(timeout=300)
                    if isinstance(incoming, OSError):
                        raise incoming
                    client = incoming
                except queue.Empty:
                    return
                try:
                    if not client.poll(10):
                        return
                    options = json.loads(client.recv_bytes())
                    replies = queue.Queue()
                    threading.Thread(target=exchange, args=(worker, root, options, replies),
                                     daemon=True).start()
                    while True:
                        if client.poll():
                            return  # cancellation or lost Blender process
                        try:
                            reply = replies.get(timeout=.025)
                        except queue.Empty:
                            continue
                        if isinstance(reply, Exception):
                            raise reply
                        client.send_bytes(json.dumps(reply).encode())
                        if reply.get('finished'):
                            break
                except (EOFError, ConnectionError):
                    return
                client.close()
                client = None
        finally:
            # EOF acknowledges cancellation. Retire the endpoint before
            # Blender can start its next render on the same workspace.
            listener.close()
            stop_tree(worker)
            if client is not None:
                client.close()


def python_binary():
    folder = Path(sys.prefix) / 'bin'
    bundled = folder / ('python.exe' if os.name == 'nt' else f'python{sys.version_info.major}.{sys.version_info.minor}')
    if bundled.is_file():
        return str(bundled)
    if Path(sys.executable).stem.startswith('python'):
        return sys.executable
    raise RuntimeError('Blender Python is missing. Reinstall the full Blender distribution.')


def connect(root, budget):
    from .runtime import locate
    executable = locate()
    address = endpoint(root, executable, budget)
    try:
        return Client(address)
    except (FileNotFoundError, ConnectionRefusedError):
        pass
    with (root/'worker.log').open('ab') as log:
        process = subprocess.Popen(
            [python_binary(), '-I', str(Path(__file__).resolve()), str(root), str(executable), address, str(budget)],
            start_new_session=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    for _ in range(200):
        if process.poll() is not None:
            break
        time.sleep(.025)
        try:
            return Client(address)
        except (FileNotFoundError, ConnectionRefusedError):
            continue
    if process.poll() is None:
        process.kill()
        process.wait()
    raise RuntimeError(f"Cannot start vork. Check {root/'worker.log'}")


def render_error(reply):
    detail = reply.get('error') or str(reply)
    if 'XPC_ERROR_CONNECTION_INTERRUPTED' in detail and 'compiler service' in detail:
        return RuntimeError("Apple's Metal compiler stopped during shader compilation and the retry failed.\n" + detail)
    return RuntimeError(detail)


def render(root, options, cancelled=lambda: False, progress=lambda event: None, budget=0):
    path = root/f"frame-{options.get('_at', 0):06d}.exr"
    path.unlink(missing_ok=True)
    with connect(root, budget) as client:
        client.send_bytes(json.dumps(options).encode())
        deadline = None
        while True:
            if deadline is None and cancelled():
                deadline = time.monotonic() + 5
                client.send_bytes(b'cancel')
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('vork did not confirm cancellation. Check worker.log.')
            if not client.poll(.05):
                continue
            try:
                reply = json.loads(client.recv_bytes())
            except (EOFError, ConnectionError) as exc:
                if deadline is not None:
                    raise Cancelled() from exc
                raise RuntimeError(f"vork stopped. Check {root/'worker.log'}") from exc
            if reply.get('event') == 'progress':
                progress(reply)
                continue
            if deadline is not None and reply['finished']:
                raise Cancelled()
            print('VORK', {k: v for k, v in reply.items() if not k.startswith('_')}, flush=True)
            if not reply['ok']:
                raise render_error(reply)
            if reply['finished']:
                break
    if not path.is_file():
        raise RuntimeError(f"vork did not write {path}. Check free disk space and worker.log.")
    return path


if __name__ == '__main__':
    serve(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))
