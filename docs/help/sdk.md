SDK
Use plain TS objects or Python dicts with JSON field names. For a starter see vork help init.
Use matching SDK and renderer versions.
Regenerate SDK-written scenes with the matching SDK after upgrading.

Python 3.11+: pip install vork in a venv (Ubuntu system Python: python3-venv).
Install the renderer separately with npm install -g @voyager-so/vork, the curl
installer or the platform archive (https://github.com/voyager-so/vork#install).
TypeScript: install @voyager-so/vork with npm. Use Node 22.18+ or an older
type-stripping Node with --experimental-strip-types.
Bundled SDKs: python/ and sdk/ under ~/.local/lib/vork on Linux/macOS or
%LOCALAPPDATA%\Programs\vork on Windows. For a custom install use its python/
and sdk/. See the starter README for platform-specific venv commands.

Builders, scene writers, Session examples and schema: vork help sdk --all.
<!-- all -->
Python std(function, **options); TS named builders (e.g. roundedBox, extrude,
text). Merge returned buffers and geometry maps. See vork help std --all.
write_scene(scene, path, base_dir) / writeScene(scene, path, baseDir) rebase paths
and externalize large buffers. Base defaults to cwd; pass the original scene
directory when moving a loaded scene. Writers preserve explicit $schema; add it yourself.
Writers retire obsolete generated buffer siblings referenced by the previous JSON;
unrelated files and symlinks survive. Serialize writes and buffer reads at the same
destination. Copy JSON and all referenced files together for snapshots. New files
use 0666 subject to umask; replacement JSON keeps its mode.

render(scene_path, out, at=0) / render(path, options) return exposure and warnings;
they require current meta.json with warnings. SDK CLI phases forward stderr progress.
SDK render at and environmentImage/environment_image fps take numbers. Scene
clock fields, CLI --at and --set fps also accept rational strings.

Set camera_memory_mib=4096 on Python render() or Session(), or cameraMemoryMiB: 4096
on TypeScript render() or new Session(), to cap camera planning at 4 GiB.
A kept session uses that budget for every scene and camera edit.

For two looks at the generated starter in one Python process:
    import json
    from pathlib import Path
    from vork import Session

    scene = json.loads(Path("scene.json").read_text())
    scene["render"]["duration"] = 1
    with Session() as session:
        session.open(scene, base=".")
        session.render("before.png", profile="std/previs")
        scene["nodes"][0]["translation"][0] += 0.25
        session.open(scene, base=".")
        session.render("after.png", profile="std/previs")

        session.render("clip.mp4", frame_start=0, frame_end=1, profile="std/previs")
As with `vork render`, a range accepts a frame directory (no extension or trailing /), `%06d.exr`, `.mp4`, or `.mov`.

Session.render results include revision, reuse, installs and provisional. Edit semantics:
vork help render --all.
In Python an installed native wheel takes precedence over VORK_BIN.
Types: vork.types / TS Scene.
`TextPaint` was renamed to `Paint` in 0.7.0 (text now takes material paints too); use `Paint`.
Schema: sdk/scene.schema.json in the archive; packages/ts/scene.schema.json in source.
