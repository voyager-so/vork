# SPDX-License-Identifier: GPL-3.0-or-later
"""Locate a compatible installation or stage an explicitly approved private copy."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile

if __package__:
    from .version import VERSION
else:
    # Blender starts this file with -I, without the package on sys.path.
    import runpy
    VERSION = runpy.run_path(str(Path(__file__).with_name('version.py')))['VERSION']
BINARY = 'vork.exe' if os.name == 'nt' else 'vork'
PRIVATE = Path.home()/'.local'/'share'/'vork-blender'/VERSION
BASE = f'https://github.com/voyager-so/vork/releases/download/v{VERSION}/'
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def asset():
    machine = platform.machine().lower()
    if sys.platform == 'darwin' and machine == 'arm64' and int(platform.mac_ver()[0].split('.')[0]) >= 15:
        target = 'darwin-arm64.tar.gz'
    elif machine in ('x86_64', 'amd64') and sys.platform in ('linux', 'win32'):
        target = 'windows-x64.zip' if sys.platform == 'win32' else 'linux-x64.tar.gz'
    else:
        raise RuntimeError(f'Unsupported system {platform.platform()}. Use Apple Silicon macOS 15+, x64 Windows or x64 Linux.')
    return f'vork-{VERSION}-{target}'


def verify(path):
    return checked_version(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def checked_version(path, modified):
    result = subprocess.run([str(path), '--version'], capture_output=True, text=True,
                            timeout=10, creationflags=FLAGS)
    if result.returncode or result.stdout.split()[:2] != ['vork', VERSION]:
        raise RuntimeError(f'{path} must be vork {VERSION}. Install that version or select it with VORK_BIN.')
    return path


def locate():
    asset()
    if os.getenv('VORK_BIN'):
        return verify(Path(os.environ['VORK_BIN']).expanduser().resolve())
    candidates = [PRIVATE/BINARY, shutil.which(BINARY), Path.home()/'.local'/'bin'/BINARY]
    if os.name == 'nt':
        candidates.append(Path(os.environ['LOCALAPPDATA'])/'Programs'/'vork'/BINARY)
    failures = []
    for path in dict.fromkeys(Path(p) for p in candidates if p):
        if path.is_file():
            try:
                return verify(path)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                failures.append(str(exc))
    if failures:
        raise RuntimeError(' '.join(failures) + f' Install vork {VERSION} in Render Properties.')
    raise RuntimeError(f'Install vork {VERSION} in Render Properties. Offline, unpack the official archive and set VORK_BIN to the executable.')


_verified_device = None


def check_device(binary, modified, gpu, cancelled=lambda: False):
    global _verified_device
    identity = binary, modified, gpu
    if _verified_device == identity:
        return
    # Setup normally tries to install optional components. An empty local
    # release mirror makes this device-only check offline on all platforms.
    args = [str(binary), 'setup', '--skip-warmup']
    if gpu:
        args.extend(['--gpu', gpu])
    with tempfile.TemporaryDirectory() as mirror:
        env = dict(os.environ, VORK_DOWNLOAD_BASE=mirror, VORK_NO_UPDATE_NOTIFIER='1')
        from .bridge import run_helper
        with tempfile.TemporaryFile() as log:
            status = run_helper(args, cancelled, env=env, timeout=60,
                                stdout=subprocess.DEVNULL, stderr=log)
            log.seek(0)
            diagnostic_text = log.read().decode(errors='replace')
    if status:
        lines = diagnostic_text.splitlines()
        # Blender truncates long reports. Lead with the adapter and remedy,
        # keeping full setup diagnostics in the console via the traceback.
        diagnostic = next((line for line in lines if line.startswith('GPU:')), '')
        if not diagnostic:
            diagnostic = next((line for line in lines if line.startswith('Error:')), '')
        if not diagnostic:
            diagnostic = 'GPU check failed. Run vork setup to check the driver.'
        raise RuntimeError(diagnostic + '\n' + '\n'.join(line for line in lines if line != diagnostic))
    _verified_device = identity


def preflight(cancelled=lambda: False):
    binary = locate()
    check_device(binary, binary.stat().st_mtime_ns, os.getenv('VORK_GPU'), cancelled)
    return binary


def download_context():
    context = ssl.create_default_context()
    # Blender's standalone Python can have OpenSSL paths under /dev/null.
    # Respect configured trust stores, including lazily loaded CA directories.
    paths = ssl.get_default_verify_paths()
    if not paths.cafile and not paths.capath and not context.get_ca_certs():
        import certifi
        context.load_verify_locations(cafile=certifi.where())
    return context


def install(scratch=None):
    name = asset()
    if PRIVATE.exists():
        raise RuntimeError(f'Already installed at {PRIVATE}. Move that folder aside to reinstall.')
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch or PRIVATE.parent) as folder:
        archive = Path(folder)/name
        print('Checking release', flush=True)
        context = download_context()
        with urlopen(BASE+'SHA256SUMS', timeout=30, context=context) as response:
            entries = [line.split() for line in response.read().decode().splitlines()]
        hashes = [row[0] for row in entries if len(row) == 2 and row[1].lstrip('*') == name]
        if len(hashes) != 1:
            raise RuntimeError(f'No unique official checksum for {name}.')
        digest = hashlib.sha256()
        with urlopen(BASE+name, timeout=30, context=context) as response, archive.open('wb') as output:
            while chunk := response.read(1024*1024):
                digest.update(chunk)
                output.write(chunk)
                print(f'Downloaded {output.tell()//1048576} MiB', flush=True)
        if digest.hexdigest() != hashes[0]:
            raise RuntimeError(f'Checksum mismatch for {name}. Discarded download.')
        print('Unpacking verified release', flush=True)
        stage = Path(folder)/'runtime'
        stage.mkdir()
        if name.endswith('.zip'):
            with zipfile.ZipFile(archive) as package:
                package.extractall(stage)
        else:
            with tarfile.open(archive) as package:
                package.extractall(stage, filter='data')
        binary = verify(stage/BINARY)
        print('Checking GPU and preparing shaders', flush=True)
        subprocess.run([str(binary), 'setup'], check=True, creationflags=FLAGS)
        stage.rename(PRIVATE)
        print(f'Installed vork {VERSION} at {PRIVATE}', flush=True)


if __name__ == '__main__':
    try:
        install(sys.argv[1])
    except Exception as exc:
        sys.exit(f'{exc} Offline, unpack the official vork {VERSION} archive and point VORK_BIN at {BINARY}.')
