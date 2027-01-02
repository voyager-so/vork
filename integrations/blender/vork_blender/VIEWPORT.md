# Rendered viewport

Each RenderEngine owns a latest request, a displayed texture and a separate
session. Blender runs view_update to snapshot evaluated data and view_draw to
derive the camera from the region matrices, upload a completed texture and
draw the status. Blender draws overlays and handles selection. A timer tags
the area for redraw when a result or preparation stage changes. The worker
owns the process, environment preparation and pipes. It never calls Blender.
F12 keeps its own workspace and session. Each view costs device memory.

## Changes and refinement

Keep immutable geometry files alive with their snapshots. Reuse unchanged
mesh data and shader descriptions across adjacent snapshots. Send changed
values by JSON Pointer against the acknowledged revision. A structural
change replaces the containing collection. Use open for a new document or
an older session. The renderer still validates the resulting document and
uses its usual installation caches. Blender still walks instances and reads
changed geometry synchronously. Large exports can pause interaction.

Orbit sends only the view and resolution. Interrupt full-size refinement
with supersedes. Finish one coarse picture even under continuous motion,
including scene edits. Show a picture from each started installation before
skipping ahead to the newest snapshot and camera. After
140 ms of quiet after delivery start a fresh full-size exposure. Continue from the last
delivered id in adaptive batches of one to eight samples. Scene edits wait
for the active batch or installation. Viewport denoising defaults
to on. Filter the first scene picture and each full-size delivery with the
renderer denoiser. For camera movement use up to four samples and a small
coverage-weighted spatial filter on the worker. Moving pictures
use one third of each dimension with denoising, half without. Open the
Viewport Shading popover for sample settings and the full status when the
corner shows an exclamation mark. Zero preview samples maps
to a ceiling of 1024.

Undo uses the updated dependency graph. File load and engine destruction
retire the view and stop the worker. A process failure leaves the last
texture and an error until the next changed request starts a new session.

## Pixels and colour

See [session protocol](../../../docs/help/session.md). The client owns a
named memory slot and copies the linear RGBA reply before reuse. Overlapping
replacement requests use the float pipe to avoid racing the previous write.
Use the pipe also when allocation fails. The worker applies the scene's
OpenColorIO configuration, display, view, look, exposure and gamma before
upload to an RGBA8 texture. Older sessions supply display-referred RGBA8
and the status reports the missing float capability.

Check final colour with F12, especially with white balance, curves or HDR
displays. The region projection omits depth of field. Complex World graphs
requiring a separate bake preview against black with a warning.
