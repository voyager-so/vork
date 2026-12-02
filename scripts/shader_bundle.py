"""Release assets from the renderer's portable, content-addressed shader entries.

A bundle holds each entry as one XZ stream, `<entry name>.xz` (disk_cache.rs
reads it): a render expands only the few entries it needs.
"""
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import posixpath
import re
import shutil
import tarfile
import tempfile

ENTRY = re.compile(r'[0-9a-f]{64}\.(?:path-engine-v1|slang-variant-v1|slang-program-v2|slang-resolve-v2|aov-resolve-v1|slang-closed-input-v1)\.entry')
PACKED = re.compile(ENTRY.pattern + r'\.xz')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(binary, caches, output):
    # Preparation needs BLAKE3 to verify the renderer's existing cache envelope.
    # Packaging remains stdlib-only: its SHA-256 manifest binds these verified bytes.
    try:
        from blake3 import blake3
    except ImportError as error:
        raise RuntimeError('shader preparation requires blake3; run with uv run --with blake3==1.0.8 python scripts/prepare-shaders') from error
    entries = {}
    corrupt = {}
    for cache in caches:
        # A store holds entries as they are; a bundle beside a packaged binary holds them packed.
        for entry in sorted([*Path(cache).glob('*.entry'), *Path(cache).glob('*.entry.xz')]):
            packed = entry.suffix == '.xz'
            name = entry.name.removesuffix('.xz')
            if not ENTRY.fullmatch(name):
                continue
            data = entry.read_bytes()
            if packed:
                try:
                    data = lzma.decompress(data, format=lzma.FORMAT_XZ)
                except lzma.LZMAError:
                    data = b''
            if len(data) <= 32 or data[:32] != blake3(b'vork-cache-entry-v2\0' + name.encode() + b'\0' + data[32:]).digest():
                corrupt.setdefault(name, entry)
                continue
            entries[name] = data
    # A valid duplicate wins in either store order; a corrupt unique entry fails
    # preparation before any output is published, rather than silently losing it.
    for name, entry in corrupt.items():
        if name not in entries:
            raise ValueError(f'corrupt shader artifact: {entry}')
    if not entries:
        raise ValueError('setup produced no portable shader artifacts')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, data in entries.items():
        # CRC64 and LZMA2 alone: what the renderer's decoder reads.
        packed = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6)
        (output / (name + '.xz')).write_bytes(packed)
        files[name + '.xz'] = hashlib.sha256(packed).hexdigest()
    (output / 'manifest.json').write_text(json.dumps({
        'version': 2, 'binary_sha256': digest(binary), 'files': files,
    }, indent=2) + '\n')


def package(binary, source, output):
    source = Path(source)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('version') != 2 or manifest.get('binary_sha256') != digest(binary):
        raise ValueError('shader bundle must be prepared with the packaged binary')
    files = manifest['files']
    if not files:
        raise ValueError('empty shader bundle')
    for name, expected in files.items():
        if not PACKED.fullmatch(name) or digest(source / name) != expected:
            raise ValueError(f'invalid shader bundle entry: {name}')
    output = Path(output)
    output.mkdir()
    for name in [*files, 'manifest.json']:
        shutil.copy2(source / name, output / name)
    package_pipeline_seeds(binary, source, output)


# Native entries never enter the portable catalogue. The renderer selects one
# snapshot by its own exact native cache key before opening its contents.
NATIVE = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)\.pipeline-v3\.vorkseed')


def validate_seed(stream, name, binary_sha256):
    """Read the checked inventory and every entry from the same open file."""
    from blake3 import blake3

    match = NATIVE.fullmatch(name)
    if not match:
        raise ValueError(f'invalid pipeline seed name: {name}')
    blob = name.removesuffix('.vorkseed') + '.entry'
    ledger = match[1] + '.pipeline-keys-v3.entry'
    digest = stream.read(32)
    length = stream.read(4)
    size = int.from_bytes(length, 'little')
    if len(length) != 4 or not 0 < size <= 1024 * 1024:
        raise ValueError('invalid pipeline seed manifest size')
    header_bytes = stream.read(size)
    header = json.loads(header_bytes)
    if header.get('version') != 2 or header.get('binary_sha256') != binary_sha256:
        raise ValueError('pipeline seed must be prepared with the packaged binary')
    inventory = header['entries']
    names = [item[0] for item in inventory]
    min_entries = 2 if match[1].endswith('.queued-path') else 3
    if (len(names) < min_entries or len(set(names)) != len(names) or names[-2:] != [ledger, blob]
            or any(not ENTRY.fullmatch(n) for n in names[:-2])):
        raise ValueError(f'pipeline seed name and inventory disagree: {name}')
    outer = hashlib.sha256(length + header_bytes)
    for entry, count in inventory:
        if type(count) is not int or count <= 32:
            raise ValueError(f'invalid pipeline seed entry size: {entry}')
        # Bound reads by the actual file, including for a damaged size field.
        checked = blake3(b'vork-cache-entry-v2\0' + entry.encode() + b'\0')
        envelope = stream.read(32)
        outer.update(envelope)
        remaining = count - 32
        if entry == ledger:
            if remaining < 32 or remaining % 32:
                raise ValueError('invalid pipeline key ledger')
            binding = stream.read(32)
            outer.update(binding)
            checked.update(binding)
            remaining -= 32
        if entry == blob and binding != envelope:
            raise ValueError('ledger belongs to a different driver blob')
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError(f'truncated pipeline seed entry: {entry}')
            checked.update(chunk)
            outer.update(chunk)
            remaining -= len(chunk)
        if checked.digest() != envelope:
            raise ValueError(f'damaged pipeline seed entry: {entry}')
    if stream.read(1) or outer.digest() != digest:
        raise ValueError(f'damaged pipeline seed: {name}')


def write_pipeline_seeds(binary, cache, directory):
    path_blobs = sorted(cache.glob('*.queued-path.pipeline-v3.entry'))
    general_blobs = sorted(set(cache.glob('*.pipeline-v3.entry')) - set(path_blobs))
    if len(general_blobs) != 1:
        raise ValueError(f'expected one general native cache from the GPU workload, found {len(general_blobs)}')
    general_blob, = general_blobs
    portable = sorted(p for p in cache.glob('*.entry') if ENTRY.fullmatch(p.name))
    binary_sha256 = digest(binary)
    seeds = [_write_pipeline_seed(binary_sha256, general_blob, directory, portable)]
    # The general seed already carries portable artifacts. The queued Vulkan
    # path seed carries only its own native blob and ledger.
    seeds.extend(_write_pipeline_seed(binary_sha256, blob, directory, []) for blob in path_blobs)
    return seeds


def _write_pipeline_seed(binary_sha256, blob, directory, portable):
    ledger = blob.with_name(blob.name.replace('.pipeline-v3.', '.pipeline-keys-v3.'))
    entries = [*portable, ledger, blob]
    manifest = json.dumps({
        'version': 2, 'binary_sha256': binary_sha256,
        'entries': [(p.name, p.stat().st_size) for p in entries],
    }, separators=(',', ':')).encode()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / blob.with_suffix('.vorkseed').name
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('w+b') as stream:
            stream.write(bytes(32))
            stream.write(len(manifest).to_bytes(4, 'little'))
            stream.write(manifest)
            for entry in entries:
                with entry.open('rb') as source:
                    shutil.copyfileobj(source, stream)
            stream.seek(32)
            checksum = hashlib.file_digest(stream, 'sha256').digest()
            stream.seek(0)
            stream.write(checksum)
            stream.seek(0)
            validate_seed(stream, target.name, binary_sha256)
        temporary.chmod(0o644)
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def package_pipeline_seeds(binary, source, output):
    directory = source / 'pipeline-seeds'
    seeds = sorted(directory.glob('*.vorkseed'))
    if seeds:
        binary_hash = digest(binary)
        target = output / 'pipeline-seeds'
        target.mkdir()
        for artifact in seeds:
            path = target / artifact.name
            shutil.copyfile(artifact, path)
            with path.open('rb') as staged:
                validate_seed(staged, artifact.name, binary_hash)
            path.chmod(0o644)


def verify_archive_seeds(archive, expected):
    """Check final tar members, regular-file type, inventory and content."""
    prefix = 'shaders/pipeline-seeds/'
    seen = set()
    with tarfile.open(archive, 'r|*') as package:
        for member in package:
            if not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if (not member.isfile() or name not in expected or name in seen
                    or hashlib.file_digest(package.extractfile(member), 'sha256').hexdigest() != expected[name]):
                raise ValueError(f'invalid pipeline seed member in {archive.name}: {member.name}')
            seen.add(name)
    if seen != expected.keys() or not seen:
        raise ValueError(f'missing expected pipeline seed in {archive.name}')


def dist_native_inventory(package):
    """Return digests of verified seeds bound to the one packaged executable."""
    prefix = 'shaders/pipeline-seeds/'
    members = package.getmembers()
    seeds = [m for m in members if m.name.startswith(prefix)]
    binaries = [m for m in members if posixpath.normpath(m.name).lstrip('/') == 'vork']
    if len(binaries) != 1 or binaries[0].name != 'vork' or not binaries[0].isfile():
        raise ValueError('expected one regular vork executable in dist archive')
    with package.extractfile(binaries[0]) as binary:
        binary_hash = hashlib.file_digest(binary, 'sha256').hexdigest()
    inventory = {}
    for member in seeds:
        name = member.name[len(prefix):]
        if not member.isfile() or name in inventory:
            raise ValueError(f'invalid or duplicate seed member {member.name}')
        with package.extractfile(member) as src:
            validate_seed(src, name, binary_hash)
            src.seek(0)
            inventory[name] = hashlib.file_digest(src, 'sha256').hexdigest()
    return binary_hash, inventory


# Kept with the operator bundle as evidence, outside the published assets.
NOTARISED_DIST = 'notarised-dist.tar.gz'


def check_notary_receipt(receipt, archive):
    result = json.loads(receipt.read_text())
    with archive.open('rb') as stream:
        expected = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (not isinstance(result, dict) or result.get('status') != 'Accepted'
            or not result.get('submission_id') or result.get('archive_sha256') != expected):
        raise ValueError('expected an Accepted receipt for the original dist gzip')
    return expected


def seed_member(name, size):
    member = tarfile.TarInfo('shaders/pipeline-seeds/' + name)
    member.size = size
    return member


def check_tar_padding(stream, minimum):
    """The append may replace only the original tar end marker and zero padding."""
    size = 0
    while chunk := stream.read(1024 * 1024):
        if chunk.strip(b'\0'):
            raise ValueError('unexpected data after the last tar member')
        size += len(chunk)
    if size < minimum or stream.tell() % tarfile.BLOCKSIZE:
        raise ValueError('incomplete tar end marker')


def notarised_inventory(receipt, original, final):
    """Verify the Accepted original and the exact bytes before and after its one addition."""
    original_hash = check_notary_receipt(receipt, original)
    with tarfile.open(final, 'r:gz') as package:
        binary_hash, inventory = dist_native_inventory(package)
        if not inventory:
            with final.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != original_hash:
                    raise ValueError('seedless Mac archive differs from the notarised original')
            return binary_hash, inventory
        member = package.getmembers()[-1]
        if len(inventory) != 1 or member.name != 'shaders/pipeline-seeds/' + next(iter(inventory)):
            raise ValueError('expected exactly one appended seed')
        # Compare even the raw tar headers, including modes, link targets and PAX
        # metadata. The only allowed addition is the regular data member we emit.
        candidate = package.fileobj
        candidate.seek(0)
        with gzip.open(original, 'rb') as signed:
            remaining = member.offset
            while remaining:
                length = min(remaining, 1024 * 1024)
                block = signed.read(length)
                if len(block) != length or candidate.read(length) != block:
                    raise ValueError('original notarised tar members changed')
                remaining -= length
            check_tar_padding(signed, 2 * tarfile.BLOCKSIZE)
        header = seed_member(next(iter(inventory)), member.size).tobuf()
        if candidate.read(len(header)) != header or candidate.tell() != member.offset_data:
            raise ValueError('unexpected metadata on the appended seed')
        candidate.seek(member.size, os.SEEK_CUR)
        check_tar_padding(candidate, 2 * tarfile.BLOCKSIZE)
    return binary_hash, inventory


def append_dist_seed(raw, donor):
    """Append one regular seed member to the dist workflow's original tar stream."""
    with tarfile.open(raw, 'a:') as tar, donor.open('rb') as src:
        if any(m.name == 'shaders/pipeline-seeds' or m.name.startswith('shaders/pipeline-seeds/')
               for m in tar.getmembers()):
            raise ValueError('dist input already contains a native seed directory')
        tar.addfile(seed_member(donor.name, os.fstat(src.fileno()).st_size), src)
    # Validate the bytes sealed into this private tar even if the supplied
    # sidecar was replaced or edited while the operator was staging it.
    with tarfile.open(raw, 'r:') as tar:
        _, inventory = dist_native_inventory(tar)
        return inventory


def seal_dist_gzip(archive, donor, raw, gz):
    """Reconstruct the final gzip from the hosted archive and one verified donor."""
    with gzip.open(archive, 'rb') as src, raw.open('wb') as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    expected = append_dist_seed(raw, donor)
    with raw.open('rb') as src, gz.open('wb') as dst:
        with gzip.GzipFile(filename='', fileobj=dst, mode='wb', compresslevel=9, mtime=0) as compressed:
            shutil.copyfileobj(src, compressed, 1024 * 1024)
    return expected


def seal_dist_archive(archive, seeds, output):
    """Append a validated operator donor to the hosted tar, preserving its members.
    Fixed seed metadata and gzip header allow prepare to reproduce the tested bytes.
    """
    donors = list(seeds.iterdir())
    if len(donors) != 1 or not donors[0].is_file():
        raise ValueError(f'expected one release seed under {seeds}')
    donor, = donors
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        raw = stage / 'dist.tar'
        gz = stage / archive.name
        xz = gz.with_suffix('.xz')
        expected = seal_dist_gzip(archive, donor, raw, gz)
        with raw.open('rb') as src, lzma.open(xz, 'wb', preset=9) as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        for path in (gz, xz):
            verify_archive_seeds(path, expected)
        for path in (gz, xz):
            path.replace(output / path.name)
