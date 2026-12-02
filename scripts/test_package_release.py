#!/usr/bin/env python3
"""Exercise release archive contents with local fixture toolchains; no downloads."""
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import runpy
import subprocess
import shutil
import tarfile
import tempfile
import tomllib
import unittest
from unittest.mock import patch
import sys
from blake3 import blake3
from shader_bundle import (NOTARISED_DIST, dist_native_inventory, export, notarised_inventory, package,
                           package_pipeline_seeds, seal_dist_archive, write_pipeline_seeds)
from shader_compiler import preparation_identity
from release_inventory import registry_runtime
from runtime_platform import check_runtime_platform, macos_manifest, verify_macos_manifest
import struct

from test_support import write_executable

PAYLOAD = b"compiled shader fixture"
def envelope(name, payload=PAYLOAD):
    return blake3(b'vork-cache-entry-v2\0' + name.encode() + b'\0' + payload).digest() + payload

ROOT = Path(__file__).resolve().parents[1]


class PackageReleaseTests(unittest.TestCase):
    def test_complete_runtime_must_fit_advertised_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = root / 'vork'; companion = root / 'compiler'
            engine.write_bytes(b'\x7fELF GLIBC_2.34')
            companion.write_bytes(b'\x7fELF GLIBC_2.35')
            self.assertEqual(check_runtime_platform([engine, companion], 'linux-x64'), (2, 35))
            companion.write_bytes(b'\x7fELF GLIBC_2.39')
            with self.assertRaisesRegex(ValueError, 'compiler requires glibc 2.39'):
                check_runtime_platform([engine, companion], 'linux-x64')
            def macho(major):
                header = bytearray(32)
                struct.pack_into('<I', header, 0, 0xfeedfacf)
                struct.pack_into('<I', header, 16, 1)
                return header + struct.pack('<IIIIII', 0x32, 24, 1, major << 16, 0, 0)
            engine.write_bytes(macho(11)); companion.write_bytes(macho(15))
            self.assertEqual(check_runtime_platform([engine, companion], 'darwin-arm64'), (15, 0, 0))
            companion.write_bytes(macho(26))
            with self.assertRaisesRegex(ValueError, 'compiler requires macOS 26.0'):
                check_runtime_platform([engine, companion], 'darwin-arm64')

    def test_universal_runtime_checks_every_slice(self):
        def macho(major, cpu):
            return struct.pack('<IIIIIIII', 0xfeedfacf, cpu, 0, 6, 1, 24, 0, 0) + struct.pack('<IIIIII', 0x32, 24, 1, major << 16, 0, 0)

        with tempfile.TemporaryDirectory() as tmp:
            companion = Path(tmp) / 'universal.dylib'
            for endian in ('>', '<'):
                for wide in (False, True):
                    fields = 'IIQQII' if wide else 'IIIII'
                    magic = 0xcafebabf if wide else 0xcafebabe
                    for floor in (15, 26):
                        # Put the arm64 slice second, after a valid x86_64 slice.
                        slices = [(0x1000007, macho(11, 0x1000007)), (0x100000c, macho(floor, 0x100000c))]
                        offset = 4096
                        directory = bytearray(struct.pack(endian + 'II', magic, 2))
                        payload = bytearray()
                        for cpu, data in slices:
                            entry = (cpu, 0, offset, len(data), 12) + ((0,) if wide else ())
                            directory.extend(struct.pack(endian + fields, *entry))
                            payload.extend(data.ljust(4096, b'\0'))
                            offset += 4096
                        data = directory.ljust(4096, b'\0') + payload
                        companion.write_bytes(data)
                        with self.subTest(endian=endian, wide=wide, floor=floor):
                            if floor == 15:
                                self.assertEqual(check_runtime_platform([companion], 'darwin-arm64'), (15, 0, 0))
                            else:
                                with self.assertRaisesRegex(ValueError, 'requires macOS 26.0'):
                                    check_runtime_platform([companion], 'darwin-arm64')
                        # Truncating the file inside the second slice must not
                        # let a valid first slice qualify the package.
                        companion.write_bytes(data[:8193])
                        with self.assertRaisesRegex(ValueError, 'invalid universal Mach-O slice'):
                            check_runtime_platform([companion], 'darwin-arm64')
            for data in (b'\xca\xfe\xba\xbe', struct.pack('>II', 0xcafebabe, 0),
                         struct.pack('>II', 0xcafebabe, 0xffffffff), b'\xfe\xed\xfa\xcf'):
                companion.write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'Mach-O'):
                    check_runtime_platform([companion], 'darwin-arm64')

    def test_macos_inventory_binds_all_companions_and_patch_versions(self):
        def macho(version, command=0x32, platform=1):
            return struct.pack('<IIIIIIII', 0xfeedfacf, 0x100000c, 0, 6, 1, 24, 0, 0) + struct.pack('<IIIIII', command, 24, platform, version, 0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'vork').write_bytes(macho(11 << 16))
            (root / 'vork-slang-filesystem').write_bytes(macho(15 << 16))
            library = root / 'lib.dylib'
            library.write_bytes(macho(15 << 16))
            (root / 'alias.dylib').symlink_to('lib.dylib')
            (root / 'resource').write_text('not a binary')
            manifest = macos_manifest(root)
            self.assertEqual(len(manifest['files']), 4)
            self.assertEqual(manifest['minimum_macos'], '15.0.0')
            self.assertEqual(manifest['maximum_minos'], '15.0.0')
            (root / 'macos-runtime.json').write_text(json.dumps(manifest))
            verify_macos_manifest(root)
            library.write_bytes(macho(14 << 16))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                verify_macos_manifest(root)
            library.write_bytes(macho((15 << 16) + 1))
            with self.assertRaisesRegex(ValueError, 'requires macOS 15.0.1'):
                macos_manifest(root)
            library.write_bytes(macho(15 << 16, platform=2))
            with self.assertRaisesRegex(ValueError, 'non-macOS'):
                macos_manifest(root)
            library.write_bytes(macho(15 << 16, command=0x1b))
            with self.assertRaisesRegex(ValueError, 'no deployment target'):
                macos_manifest(root)

    def test_shader_bundle_excludes_device_artifacts_and_checks_binary(self):
        with tempfile.TemporaryDirectory(prefix='vork-shader-package-') as tmp:
            root = Path(tmp)
            binary = root / 'vork'
            binary.write_bytes(b'binary')
            cache = root / 'cache'
            cache.mkdir()
            shader = 'a' * 64 + '.slang-variant-v1.entry'
            (cache / shader).write_bytes(envelope(shader))
            (cache / ('b' * 64 + '.pipeline-v1.entry')).write_bytes(b'driver')
            (cache / ('c' * 64 + '.slang-input-v1.entry')).write_bytes(b'host paths')
            closed = 'd' * 64 + '.slang-closed-input-v1.entry'
            (cache / closed).write_bytes(envelope(closed))
            export(binary, [cache], root / 'bundle')
            package(binary, root / 'bundle', root / 'shaders')
            self.assertEqual(sorted(p.name for p in (root / 'shaders').iterdir()), [shader + '.xz', closed + '.xz', 'manifest.json'])
            self.assertEqual(lzma.decompress((root / 'shaders' / (shader + '.xz')).read_bytes()), envelope(shader))
            # A bundle beside a packaged binary is read back as a store is.
            export(binary, [root / 'shaders'], root / 'again')
            self.assertEqual((root / 'again' / (shader + '.xz')).read_bytes(), (root / 'shaders' / (shader + '.xz')).read_bytes())
            binary.write_bytes(b'other binary')
            with self.assertRaisesRegex(ValueError, 'packaged binary'):
                package(binary, root / 'bundle', root / 'wrong')
            binary.write_bytes(b'binary')
            (root / 'bundle' / (shader + '.xz')).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'invalid shader bundle entry'):
                package(binary, root / 'bundle', root / 'corrupt')

    def test_renderer_fixture_is_this_exporters_format(self):
        # disk_cache.rs reads this fixture with the renderer's decoder; here it is
        # shown to be what export writes: an XZ stream of a valid store entry.
        name = '5' * 64 + '.slang-variant-v1.entry'
        fixture = ROOT / 'crates/vork-render/tests/fixtures/shipped-shader' / (name + '.xz')
        payload = bytes(((i * i >> 7) ^ (i >> 3)) & 0xff if i % 4096 < 4000 else 0 for i in range(3 << 20))
        entry = blake3(b'vork-cache-entry-v2\0' + name.encode() + b'\0' + payload).digest() + payload
        self.assertEqual(lzma.decompress(fixture.read_bytes(), format=lzma.FORMAT_XZ), entry)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); binary = root / 'vork'; binary.write_bytes(b'binary')
            bundle = root / 'bundle'; bundle.mkdir()
            shutil.copy2(fixture, bundle / fixture.name)
            export(binary, [bundle], root / 'out')
            self.assertEqual(lzma.decompress((root / 'out' / fixture.name).read_bytes()), entry)

    def test_corrupt_cache_envelopes_fail_before_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); binary=root/'vork'; binary.write_bytes(b'binary')
            cache=root/'cache'; cache.mkdir()
            name='a'*64+'.slang-variant-v1.entry'
            for index,data in enumerate((b'x'*64, envelope(name)[:-1]+b'!', b'x'*32, b'')):
                (cache/name).write_bytes(data)
                output=root/str(index)
                with self.assertRaisesRegex(ValueError,'corrupt shader artifact'):
                    export(binary,[cache],output)
                self.assertFalse(output.exists())

    def test_misplaced_valid_entry_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); binary = root / 'vork'; binary.write_bytes(b'binary')
            cache = root / 'cache'; cache.mkdir()
            name = 'a' * 64 + '.slang-variant-v1.entry'
            other = 'b' * 64 + '.slang-variant-v1.entry'
            (cache / other).write_bytes(envelope(name))
            with self.assertRaisesRegex(ValueError, 'corrupt shader artifact'):
                export(binary, [cache], root / 'output')

    def test_valid_duplicate_wins_in_either_store_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); binary=root/'vork'; binary.write_bytes(b'binary')
            good=root/'good'; good.mkdir(); bad=root/'bad'; bad.mkdir()
            name='a'*64+'.slang-program-v2.entry'
            (good/name).write_bytes(envelope(name)); (bad/name).write_bytes(b'x'*64)
            for index,caches in enumerate(([good,bad],[bad,good])):
                output=root/str(index)
                export(binary,caches,output)
                self.assertEqual(lzma.decompress((output/(name+'.xz')).read_bytes()),envelope(name))
                package(binary,output,root/f'packaged-{index}')

    def test_prepare_shader_command(self):
        with tempfile.TemporaryDirectory(prefix='vork-prepare-test-') as tmp:
            root = Path(tmp)
            binary = root / 'vork'
            write_executable(binary, f'#!{sys.executable}\nimport json, sys, os, lzma\nfrom pathlib import Path\n'
                              f'Path({str(binary.with_suffix(".args"))!r}).write_text(json.dumps(sys.argv[1:]))\n'
                              'name = "a" * 64 + ".slang-variant-v1.entry"\n'
                              '(Path(os.environ["VORK_CACHE_DIR"]) / name).write_bytes(lzma.decompress((Path(__file__).parent / "shaders" / (name + ".xz")).read_bytes()))\n')

            compiler = root / 'slang/bin/slangc'
            compiler.parent.mkdir(parents=True)
            compiler.write_bytes(b'pinned compiler fixture')
            # The prepared command fixture does not execute this compiler.
            cache_root = root / 'cache'
            cache = cache_root / preparation_identity(binary)
            cache.mkdir(parents=True)
            shader = 'a' * 64 + '.slang-variant-v1.entry'
            (cache / (shader + '.xz')).write_bytes(lzma.compress(envelope(shader)))
            obsolete = 'b' * 64 + '.slang-variant-v1.entry'
            (cache / (obsolete + '.xz')).write_bytes(lzma.compress(envelope(obsolete)))
            subprocess.run([sys.executable, str(ROOT / 'scripts/prepare-shaders'),
                            '--binary', str(binary), '--cache', str(cache_root),
                            '--output', str(root / 'shaders')], check=True)
            self.assertTrue((root / 'shaders' / (shader + '.xz')).is_file())
            self.assertFalse((root / 'shaders' / (obsolete + '.xz')).exists())
            self.assertTrue((cache / (obsolete + '.xz')).exists())
            command, *scenes = json.loads(binary.with_suffix('.args').read_text())
            self.assertEqual(command, 'prepare-release-shaders')
            self.assertIn(str(ROOT / 'crates/vork-scene/src/starter.json'), scenes)
            if (ROOT / 'scenes/release').is_dir():
                self.assertTrue({ROOT / 'examples/orbit.json', ROOT / 'examples/jitter-aa.json'} # export-example-private: guarded by private scenes directory
                                .issubset(map(Path, scenes)))
            for scene in scenes:
                self.assertIn('nodes', json.loads(Path(scene).read_text()))

    def test_operator_finalization_and_notary_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / 'vork'
            binary.write_bytes(b'signed fixture')
            payload = root / 'data'
            payload.write_bytes(b'original resource')
            archive = root / 'vork-test-darwin-arm64.tar.gz'
            with tarfile.open(archive, 'w:gz') as tar:
                for path in (binary, payload):
                    tar.add(path, arcname=path.name)
            original = archive.read_bytes()
            (root / 'package-build.json').write_text(json.dumps({
                'run_id': 'fixture', 'archive_sha256': hashlib.sha256(original).hexdigest()}))
            cache = root / 'cache'
            cache.mkdir()
            blob = 'a' * 64 + '.pipeline-v3.entry'
            ledger = 'a' * 64 + '.pipeline-keys-v3.entry'
            portable = 'b' * 64 + '.slang-variant-v1.entry'
            (cache / blob).write_bytes(envelope(blob))
            (cache / ledger).write_bytes(envelope(ledger, (cache / blob).read_bytes()[:32] + bytes(32)))
            (cache / portable).write_bytes(envelope(portable))
            seed, = write_pipeline_seeds(binary, cache, root / 'seeds')
            output = root / 'output'
            output.mkdir()
            seal_dist_archive(archive, seed.parent, output)
            candidate = output / archive.name
            with tarfile.open(candidate) as tar:
                self.assertEqual(dist_native_inventory(tar)[1], {seed.name: hashlib.sha256(seed.read_bytes()).hexdigest()})
            self.assertEqual(gzip.decompress(candidate.read_bytes()), lzma.decompress(candidate.with_suffix('.xz').read_bytes()))
            self.assertEqual(archive.read_bytes(), original)
            receipt = root / 'notary-result.json'
            receipt.write_text(json.dumps(dict(status='Accepted', submission_id='fixture',
                                               archive_sha256=hashlib.sha256(original).hexdigest())))
            self.assertEqual(list(notarised_inventory(receipt, archive, candidate)[1]), [seed.name])
            raw = gzip.decompress(candidate.read_bytes())
            def reject(changed):
                candidate.write_bytes(gzip.compress(changed))
                with self.assertRaises(ValueError):
                    notarised_inventory(receipt, archive, candidate)

            reject(raw.replace(b'original resource', b'modified resource'))
            reject(raw.replace(b'signed fixture', b'edited fixture'))
            reject(raw + b'unlisted data')
            with tarfile.open(archive) as tar:
                metadata = tar.getmember('data')
            # Re-encode a valid tar header with an altered name or mode.
            for field, value in [('name', 'renamed'), ('mode', 0o777)]:
                with self.subTest(field=field):
                    with tarfile.open(archive) as tar:
                        member = tar.getmember('data')
                    setattr(member, field, value)
                    offset = member.offset
                    header = member.tobuf()
                    self.assertEqual(offset + len(header), member.offset_data)
                    reject(raw[:offset] + header + raw[member.offset_data:])
            # Drop an original member while keeping the executable and valid donor.
            reject(raw[:metadata.offset] + raw[metadata.offset_data + 512:])
            trailing = root / 'extra.tar'
            trailing.write_bytes(raw)
            with tarfile.open(trailing, 'a:') as tar:
                tar.add(payload, arcname='extra')
            reject(trailing.read_bytes())
            candidate.write_bytes(gzip.compress(raw))

            operator_path = ROOT / 'internal/release/prepare-native'
            if not operator_path.exists():  # Private release tooling is excluded from the public export.
                return
            operator = runpy.run_path(str(operator_path))['main']
            final = root / 'operator-final'

            def return_donor(platform, runtime, directory):
                self.assertEqual(platform, 'darwin-arm64')
                self.assertEqual((runtime / 'vork').read_bytes(), binary.read_bytes())
                archive.write_bytes(b'replaced while donor was running')
                shutil.copytree(seed.parent, directory)

            with patch.dict(operator.__globals__, donate=return_donor), patch.object(
                    sys, 'argv', ['prepare-native', 'darwin-arm64', str(archive), str(final)]):
                operator()
            self.assertEqual((final / NOTARISED_DIST).read_bytes(), original)
            self.assertEqual((final / receipt.name).read_bytes(), receipt.read_bytes())
            self.assertEqual(list(notarised_inventory(final / receipt.name, final / NOTARISED_DIST,
                                                     final / archive.name)[1]), [seed.name])
            sha = hashlib.sha256((final / archive.name).read_bytes()).hexdigest()
            self.assertEqual((final / archive.with_suffix('.xz').name).read_bytes(), candidate.with_suffix('.xz').read_bytes())
            proof = json.loads((final / 'package-build.json').read_text())
            self.assertEqual(proof['source_archive_sha256'], hashlib.sha256(original).hexdigest())
            self.assertEqual(proof['archive_sha256'], sha)
            self.assertIn(sha, (final / 'SHA256SUMS').read_text())

    def test_release_rejects_short_and_wrong_source_commits(self):
        version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['workspace']['package']['version']
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        for identity in (commit[:12], commit[:12] + ('0' if commit[12] != '0' else '1') + commit[13:]):
            with self.subTest(identity=identity), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); binary = root / 'vork'
                write_executable(binary, f"#!/bin/sh\necho 'vork {version} (commit {identity}; API v2)'\n")
                result = subprocess.run([sys.executable, str(ROOT / 'scripts/package-release'),
                    '--binary', str(binary), '--platform', 'linux-x64', '--output', str(root / 'out'),
                    '--slang-toolchain', str(root / 'slang'), '--oidn-toolchain', str(root / 'oidn')],
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('does not match full source commit', result.stderr)
                self.assertFalse((root / 'out').exists())

    def test_linux_receipt_uses_legacy_cfg_only_for_historical_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = root / 'cargo.jsonl'
            reader = {
                'reason': 'build-script-executed',
                'package_id': 'path+file:///src/crates/vork-render#0.6.2',
                'cfgs': ['vork_nvdecode'],
                'env': [],
            }
            messages.write_text(json.dumps(reader) + '\n')
            binary = root / 'vork'
            binary.write_bytes(b'fixture')
            receipt = root / 'vork-build.json'
            command = [sys.executable, str(ROOT / 'scripts/linux-build-receipt.py'),
                       '--required-reader', 'nvdec:60', str(messages), str(binary), str(receipt)]
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('Cargo built portable footage', rejected.stderr)
            self.assertFalse(receipt.exists())
            subprocess.run([*command, '--legacy-nvdec'], check=True)
            self.assertEqual(json.loads(receipt.read_text())['native_footage_reader'], 'nvdec:60')

    def test_filmic_ships_beside_executable(self):
        with tempfile.TemporaryDirectory(prefix='vork-package-test-') as tmp:
            root = Path(tmp)

            def write(path, text='fixture', executable=False):
                path.parent.mkdir(parents=True, exist_ok=True)
                if executable:
                    write_executable(path, text)
                else:
                    path.write_text(text)

            version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['workspace']['package']['version']
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
            write(root / 'vork', f"#!/bin/sh\necho 'vork {version} (commit {commit}; API v2)'\n", True)
            write(root / 'vork-slang-filesystem', '#!/bin/sh\nexit 0\n', True)
            messages = root / 'cargo.jsonl'
            write(messages, json.dumps({
                'reason': 'build-script-executed',
                'package_id': 'path+file:///src/crates/vork-render#0.6.2',
                'env': [['VORK_NATIVE_FOOTAGE_READER', 'nvdec:60']],
            }) + '\n')
            build_receipt = root / 'vork-build.json'
            subprocess.run([sys.executable, str(ROOT / 'scripts/linux-build-receipt.py'),
                            '--requirements', str(ROOT / 'dist/linux-build.json'),
                            str(messages), str(root / 'vork'), str(build_receipt)], check=True)
            self.assertEqual(json.loads(build_receipt.read_text()), {
                'binary_sha256': hashlib.sha256((root / 'vork').read_bytes()).hexdigest(),
                'native_footage_reader': 'nvdec:60',
            })
            slang = root / 'slang'
            pin = json.loads((ROOT / 'dist/slang.json').read_text())['version']
            write(slang / 'bin/slangc', f'#!/bin/sh\necho {pin} >&2\n', True)
            for name in ['LICENSE', 'LICENSES/fixture', 'third-party-notices/fixture',
                         'lib/libslang-compiler.so.fixture', 'lib/libslang-glsl-module-fixture.so',
                         'lib/libslang-glslang-fixture.so', 'lib/slang-standard-module-fixture']:
                write(slang / name)
            oidn = root / 'oidn'
            pin = json.loads((ROOT / 'dist/oidn.json').read_text())
            write(oidn / 'vork-oidn.json', json.dumps({'version': pin['version'], 'platform': 'linux-x64',
                  'sha256': pin['archives']['linux-x64']['sha256']}))
            for name in ['doc/LICENSE.txt', 'doc/third-party-programs.txt', 'lib/libOpenImageDenoise.so.2', 'bin/fixture']:
                write(oidn / name)
            cache = root / 'cache'
            cache.mkdir()
            shader = 'a' * 64 + '.slang-variant-v1.entry'
            (cache / shader).write_bytes(envelope(shader))
            export(root / 'vork', [cache], root / 'shaders')
            blob = 'b' * 64 + '.pipeline-v3.entry'
            ledger = 'b' * 64 + '.pipeline-keys-v3.entry'
            (cache / blob).write_bytes(envelope(blob, b'native fixture'))
            (cache / ledger).write_bytes(envelope(ledger, (cache / blob).read_bytes()[:32] + bytes(range(32))))
            path_blob = 'c' * 64 + '.queued-path.pipeline-v3.entry'
            path_ledger = 'c' * 64 + '.queued-path.pipeline-keys-v3.entry'
            (cache / path_blob).write_bytes(envelope(path_blob, b'path fixture'))
            (cache / path_ledger).write_bytes(envelope(path_ledger, (cache / path_blob).read_bytes()[:32]))
            seed, path_seed = write_pipeline_seeds(root / 'vork', cache, root / 'shaders/pipeline-seeds')
            data = path_seed.read_bytes()
            header_size = int.from_bytes(data[32:36], 'little')
            manifest = json.loads(data[36:36 + header_size])
            self.assertEqual([name for name, _ in manifest['entries']], [path_ledger, path_blob])
            wrong = seed.with_name('d' * 64 + '.pipeline-v3.vorkseed')
            seed.rename(wrong)
            with self.assertRaisesRegex(ValueError, 'name and inventory disagree'):
                package_pipeline_seeds(root / 'vork', root / 'shaders', root)
            wrong.rename(seed)
            command = [sys.executable, str(ROOT / 'scripts/package-release'), '--binary', str(root / 'vork'),
                       '--platform', 'linux-x64', '--output', str(root / 'out'),
                       '--slang-toolchain', str(slang), '--oidn-toolchain', str(oidn)]
            saved_receipt = build_receipt.rename(root / 'receipt.saved')
            missing_receipt = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(missing_receipt.returncode, 0)
            self.assertIn('requires a build receipt', missing_receipt.stderr)
            saved_receipt.rename(build_receipt)
            subprocess.run(command, check=True)
            archive = next((root / 'out').glob('*.tar.gz'))
            # The .tar.xz is the same tar stream, and both are in SHA256SUMS.
            compact = archive.with_name(archive.name.removesuffix('.gz') + '.xz')
            self.assertEqual(lzma.decompress(compact.read_bytes()), gzip.decompress(archive.read_bytes()))
            self.assertEqual({row.split('  ')[1]: row.split('  ')[0] for row in (root / 'out/SHA256SUMS').read_text().splitlines()},
                             {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (archive, compact)})
            with tarfile.open(archive) as package:
                benchmark = 'benchmarks/2d-export.md'
                self.assertEqual(package.extractfile(benchmark).read(), (ROOT / benchmark).read_bytes())
                self.assertIn('vork', package.getnames())
                self.assertEqual(package.extractfile('vork-build.json').read(), build_receipt.read_bytes())
                for name in ('SKILL.md', 'references/shot.md', 'references/assets.md'):
                    skill = 'skills/vork/' + name
                    self.assertEqual(package.extractfile(skill).read(), (ROOT / skill).read_bytes())
                for snapshot in (seed, path_seed):
                    member = package.getmember(f'shaders/pipeline-seeds/{snapshot.name}')
                    self.assertEqual(package.extractfile(member).read(), snapshot.read_bytes())
                    self.assertEqual(member.mode & 0o444, 0o444)
                self.assertIn('vork-slang-filesystem', package.getnames())
                sdk_metadata = json.loads(package.extractfile('sdk/package.json').read())
                self.assertEqual(sdk_metadata['exports'], {
                    '.': {'types': './index.d.ts', 'import': './index.js'},
                    './scene.schema.json': './scene.schema.json',
                })
                self.assertEqual(sdk_metadata['engines'],
                                 json.loads((ROOT / 'packages/ts/package.json').read_text())['engines'])
                builder = package.extractfile('python/vork/fluid.py').read()
                self.assertEqual(builder, (ROOT / 'packages/python/vork/fluid.py').read_bytes())
                namespace = {}
                exec(compile(builder, 'fluid.py', 'exec'), namespace)
                self.assertTrue(callable(namespace['build']))
                for path in ('sdk/index.js', 'sdk/index.d.ts', 'sdk/scene.schema.json'):
                    self.assertIn(path, package.getnames())
                expected = {line for line in (ROOT / 'dist/example-payload.txt').read_text().splitlines()
                            if line and not line.startswith('#')}
                actual = {entry.name for entry in package.getmembers()
                          if entry.isfile() and entry.name.startswith(('examples/', 'skills/'))}
                self.assertEqual(actual, expected)
                self.assertNotIn('examples/murmuration/scene.json', actual) # export-example-absent: asserts private scene is excluded
                self.assertIn('examples/murmuration/launch/skim.json.in', actual)
                self.assertIn('examples/cake/scene.json.in', actual)
                for name in ('vignette.slang', 'chromatic-dispersion.slang', 'glare.slang',
                             'highlight.slang', 'glare-streaks.json'):
                    self.assertIn('examples/compositor-effects/' + name, actual)
                for path in ('LICENSE', 'sdk/LICENSE', 'python/LICENSE'):
                    self.assertEqual(package.extractfile(path).read(), (ROOT / 'LICENSE').read_bytes())
                self.assertNotIn('LICENSE-MIT', package.getnames())
                self.assertNotIn('LICENSE-APACHE', package.getnames())
                self.assertFalse(any(p.startswith('integrations/') for p in package.getnames()))
                self.assertEqual(lzma.decompress(package.extractfile('shaders/' + shader + '.xz').read()), envelope(shader))
                path = 'libraries/blender/filmic.exr'
                self.assertEqual(package.extractfile(path).read(), (ROOT / path).read_bytes())
                self.assertNotIn('libraries/std/agx.exr', package.getnames())
                tree = root / 'tree'
                package.extractall(tree, filter='data')
            runtime = registry_runtime(tree, 'linux-x64')
            self.assertTrue({'vork', 'vork-slang-filesystem', 'vork-build.json', 'LICENSE', 'NOTICE', path,
                             'shaders/' + shader + '.xz'}.issubset(runtime))
            self.assertFalse(any(name == 'README.md' or name.startswith(
                ('benchmarks/', 'examples/', 'skills/', 'sdk/', 'python/')) for name in runtime))
            (tree / 'benchmarks/undeclared.md').touch()
            with self.assertRaisesRegex(ValueError, 'unexpected release content: benchmarks/undeclared.md'):
                registry_runtime(tree, 'linux-x64')
            # A hosted job must never silently produce a cold archive.
            shutil.rmtree(root / 'shaders')
            missing = subprocess.run([sys.executable, str(ROOT / 'scripts/package-release'),
                '--binary', str(root / 'vork'), '--platform', 'linux-x64', '--output', str(root / 'missing'),
                '--slang-toolchain', str(slang), '--oidn-toolchain', str(oidn)], capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('portable shaders are required', missing.stderr)
            self.assertIn(hashlib.sha256(archive.read_bytes()).hexdigest(),
                          (root / 'out/SHA256SUMS').read_text())


if __name__ == '__main__':
    unittest.main()
