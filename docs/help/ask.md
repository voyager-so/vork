ASK
vork ask SCENE|- QUESTIONS|- [--set camera=NAME]
JSON lists in/out (same order). Use '-' for either SCENE or QUESTIONS to read stdin.
at gives scene seconds or a list with one answer per time.
Canvas nodes support transform, bounds and screen in output pixels.
node + read: transform|bounds|screen. Masks/clips/filters refuse dependent
canvas bounds/screen. 3D: instance picks copy, camera picks view. screen returns
projected bounds and inside (fraction in frame; ignores occlusion).
image + read: info.
{"asset":"model.glb","read":"info"} reads glTF/GLB, FBX, SPZ or Gaussian PLY on the CPU.
Use an asset node's file path, or any path relative to SCENE (absolute paths work).
For a bare file in a POSIX shell, run this from its directory.
  printf '%s\n' '{"version":2,"nodes":[]}' | vork ask - '[{"asset":"model.glb","read":"info"}]'
Read bounds.vork for imported geometry and bounds.asset for geometry in the asset frame.
Each is [min,max] in the rest pose, or null for empty bounds.
For FBX, both bounds are in vork's frame (metres, +Y up): the importer converts FBX units
and axes on read, so source_to_vork is identity. Node bounds include descendants
before scene placement and overrides. See vork help nodes for override keys.
import_convention describes the import frame (+Y up, +Z front, metres), or null
for Gaussian captures. source_to_vork is a column-major matrix. Check the model's
actual facing in a previs render.
Counts sum distinct imported meshes and their vertices
after flat-normal generation. Instances count mesh placements (one per capture).
Clip durations are in seconds from zero. Node rows include file and parent indices and
a column-major transform from node-local coordinates to the vork import frame.
primitive_materials lists each primitive's material before scene overrides. Match mesh
to nodes[].mesh and material to materials[].index. A null material selects the default.
Rows are ordered by mesh, then by primitive (its zero-based index within the mesh).
FBX uses indices from the converted document. Shared meshes appear once.
primitive_material_count includes rows beyond the limit. Gaussian captures have zero rows.
Full totals and overall bounds are always returned. Lists show up to 1024 entries
each. Long names and warning details are shortened.
{"text":"title","read":"size"}: canvas layout box, line_count, lines with
advance/baseline in local pixels.
{"path":"curve","read":"length"}: canvas length in local units, ignores pathLength.
3D: field names a path; buffer accepts optional range [first,count] or read count.
audio names a subtree; window [start,end) seconds required; at offsets it
(default 0). Omit read for 48 kHz stereo samples. file writes WAV or analysis
JSON; requires one at time.
read loudness: rms, peak, rms_dbfs, peak_dbfs (silence: null dBFS; no LUFS/true peak).
read spectrum: Hann-windowed mono average; magnitudes and frequency_step in Hz.
<!-- generated-limits:start -->
Spectrum window: 4..65536 power-of-two samples at 48000 Hz.
<!-- generated-limits:end -->

Inside a composited canvas group, path length and text size use the child's local
geometry. Transform includes the group's placement. Bounds and screen that depend
on a group compositor report its name because its shader can move or replace pixels.
