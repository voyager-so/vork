# Rendering from Python

With the installed add-on enabled, run this in Blender's Python environment.

```python
import bpy
s = bpy.context.scene
s.render.engine = 'VORK'
bpy.ops.vork.check()
s.cycles.samples = 8
s.render.filepath = '//frames/shot-'
s.render.image_settings.file_format = 'PNG'
s.render.use_overwrite = False
s.render.use_placeholder = False
bpy.ops.render.render(animation=True)
```

For a still call `bpy.ops.render.render(write_still=True)`.

Set a low resolution percentage and a small Cycles sample count, turn off
denoising for diagnostics and render the same frame again after an edit.
The helper keeps one `vork session` alive for five idle minutes. An unchanged
frame should report `reused` on open. Each frame still evaluates and compares
mesh and material data on the CPU. The session reads changed files from the
cache. Position, normal, UV, named attribute and index buffers are written
independently. VORK_TIMING reports export, session and EXR readback seconds.
An unchanged frame warning can also indicate a deliberate hold.
