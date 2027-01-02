# SPDX-License-Identifier: GPL-3.0-or-later
from vork_blender.version import VERSION
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

root = Path(__file__).resolve().parent
with ZipFile('vork_blender.zip', 'w') as archive:
    for path in sorted((root / 'vork_blender').iterdir()):
        if path.is_file() and (path.suffix in {'.py', '.slang', '.md', '.txt', '.svg'} or path.name == 'LICENSE'):
            entry = ZipInfo(path.relative_to(root).as_posix())
            entry.external_attr = 0o100644 << 16
            data = path.read_bytes()
            if path.name == '__init__.py':
                version = tuple(map(int, VERSION.removesuffix('-dev').split('.')))
                data = data.replace(b"'version': (0, 0, 0)", f"'version': {version!r}".encode(), 1)
            elif path.name == 'version.py':
                data = f'# SPDX-License-Identifier: GPL-3.0-or-later\nVERSION = {VERSION!r}\n'.encode()
            archive.writestr(entry, data, ZIP_DEFLATED)
