# vork Python SDK

**vork is the 3D, VFX and motion graphics engine for AI agents.** Your agent writes a
scene as code, renders it on your GPU, looks at the frame and fixes it.
[vork.world](https://vork.world) · [GitHub](https://github.com/voyager-so/vork)

Requires Python 3.11+. Install the SDK from PyPI:

```sh
pip install vork
```

The SDK contains no renderer. For `std()` and `render()`, install it separately:

```sh
npm install -g @voyager-so/vork
```

Keep npm's optional dependencies enabled and use matching SDK and renderer versions.
Or use the [curl installer or platform archive](https://github.com/voyager-so/vork#install).
The renderer must be on PATH, or set `VORK_BIN` to the vork executable.
When using a development renderer, take the SDK from the same source commit.
Types and scene writing work without the renderer.

`from vork import Scene, std, write_scene`
exposes the scene type, the shared CLI engines and scene writing:

```python
from vork import Scene, std, write_scene

shape = std('rounded_box', name='block', size=[2,1,1], radius=0.1)
scene: Scene = {'version': 2, **shape,
                'nodes': [{'type': 'mesh', 'geometry': 'block'},
                          {'type': 'camera', 'translation': [3, 2, 5], 'target': [0, 0, 0]}]}
write_scene(scene, 'block.json')  # block.json + its immutable buffer sidecar
```

`write_scene(scene, path, base_dir=None)` mirrors the TypeScript `writeScene`: resource paths
resolve against `base_dir` (default the working directory) and are written relative to the
scene; inline buffers of 4 KiB or more (std shapes, bulky mesh data) go to one
`PATH.buffers.UUID.bin` sidecar. The input is not modified.

`std(function, argument)` or `std(function, **options)` invokes `vork std` using JSON.
Set `VORK_BIN` to choose the executable. Maths, tracks and settings are plain Python and scene data.

`render('shot.json', 'still.png', at=0, profile='std/previs')` runs `vork render` with render-time
options (`at`, `profile`, `set`, `channels`); the scene file is unchanged.

Regenerate with `scripts/generate-docs`; check with `python3 packages/python/generate.py --check`.

Custom Slang programs declare vertex inputs as `Attribute<float>` through
`Attribute<float4>`. The generated `AttributeBinding` type keeps JSON bindings
such as `{"attribute": "COLOR_0", "channel": "rgb", "factor": [1, 0.5, 1]}`.
`read_attribute(inputs.tint, ctx)` returns value and screen footprints (`dx`, `dy`)
in raster and ray shading. Installation checks names and types on every bound mesh.

Scene writes complete the sidecar before atomically replacing the JSON, then remove
obsolete generated sidecars referenced by the replaced JSON. Referenced resources and
unrelated files are preserved. Serialize saves to the same destination and finish reading
its buffers before regenerating it; copy the whole scene tree for a lasting snapshot.
Fresh files use ordinary permissions (0666 masked by umask); replacement JSON preserves
its existing permissions. Failed publication removes the new sidecar and keeps the old scene.

`render()` prints the CLI exposure lines and returns `{exposure: [{output, exposure}], warnings}`.
`warnings` contains `{code, requested, dropped}` records for requested effects
omitted or substituted by the renderer, also printed prominently by the CLI and
written into each render metadata sidecar. Check this array before accepting a render.
Each summary contains `frames`, `coverage` (mean alpha), `clipped`, `near_black`, `mean`, and
`worst_clipped`/`worst_near_black` (`share`, absolute `frame`). EXR and control-only
outputs have no entry. Statistics weight display RGB by alpha; empty coverage gives
null metrics and worst-frame entries. Clip averages exclude empty frames. `clipped` is a display
channel at 99% or more, where a view ran out of range; a canvas with no world, view or
compositor shows authored colours as they are and gives null `clipped` and `worst_clipped`. Values
retain full precision from the output metadata.

Surface programs author emitted light once with OpenPBR `emission_color` and
`emission_luminance`; hits and light samples share that evaluation. Use `lit`
for authored glow that should not become a sampled light.

Scene JSON may include `"$schema": "https://voyager.so/vork/schema/scene.schema.json"` for editor
completion and validation. This metadata does not affect rendering and is never
fetched by vork. `vork init` includes it automatically. SDK writers preserve an explicit `$schema`
but do not insert one. SDK render helpers require the current completion metadata
contract, including its `warnings` list.

## Animate a joint and cut to another camera

`Timeline` writes regular v2 animation tracks. Use the names of nodes in the scene
and the imported joint's name, path or index address (such as `#12`).

```python
from vork.timeline import Timeline

edit = Timeline(fps=24)
edit.camera_cut('Wide', frame=0)
edit.camera_cut('Hand detail', frame=48)
edit.pose_keyframe_insert('Athlete', 'RightHand', 'rotation_quaternion',
                          [1, 0, 0, 0], frame=0)
edit.pose_keyframe_insert('Athlete', 'RightHand', 'rotation_quaternion',
                          [0.9238795, 0, 0.3826834, 0], frame=12)
scene.setdefault('animation', []).append(edit.layer())
```

Frame zero starts at time zero. A cut takes effect at the start of its frame.
Use an exact rate such as `'30000/1001'` for fractional FPS. Inserting a key twice
at the same frame replaces it. Each call to `layer()` returns an independent snapshot.
For other properties use `keyframe_insert(path, value, frame=...)`. The helper supports
`LINEAR` and `STEP`, and camera cuts use `STEP`.

Joint transforms are **absolute local values in the imported asset's axes**.
Blender's pose-channel deltas need the rest transform applied before insertion.
`location` and `scale` take three numbers. `rotation_quaternion` accepts Blender's
WXYZ order and emits a normalized XYZW rotation. Convert scene axes separately
when importing Blender coordinates. Vork's up axis is Y.

`vork.rig.solve_two_bone(root, target, pole, upper=..., lower=...)` computes
elbow and tip positions in the coordinate system of the inputs. A target
outside the limb's reach returns the nearest reachable point and sets
`reachable=False`. An optional `previous_bend` direction stabilizes a collinear
pole. Use the returned positions and the rig's bind axes to construct the
local joint rotations you key. The solver preserves both segment lengths.
