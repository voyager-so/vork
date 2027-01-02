# Before rendering a film

Read `~/.cache/vork-blender/check.json` or the printed VORK_CHECK array.
Each entry has a stable machine-readable `code` such as `missing_image`,
`missing_camera` or `compositor_pass`. Read `reason` for details. It identifies the object, material and node when known, the reason,
the visible effect and a suggested alternative. Empty names mean the diagnostic
applies more broadly or the translator could not identify the source. The operator
uses the viewport graph. Each render refreshes the report from the render graph,
so check a still at the frame of interest with render modifiers enabled.
An empty array cannot certify fidelity. Inspect the actual picture, especially
when external fonts, simulation caches or images might be missing.

Blender owns the frame range, file encoding, display transform and compositor.
Combined is scene-linear. Depth, world-space Normal and Diffuse Color
are optional. With motion blur these auxiliary passes use the last shutter
sample. Cryptomatte uses exported identifiers. Check the multilayer EXR before relying on
it, especially across topology changes. View layers respect collection exclusions. Material overrides are unsupported.
Disable stereo. Render regions crop the full camera result and save no GPU work.

For procedural textures, the closest tested settings are Wave bands, 3D
Noise fBM (Factor and Color), and 3D Voronoi F1 and F2 with Euclidean
distance and zero detail. Other modes, channel seeds and texture filtering
can differ. Bake critical inputs to images. Hair and particle paths use
tube geometry with the assigned material. Baked gas can supply color and
temperature grids to a Principled Volume. For Mantaflow fire, bake the gas
domain and set Temperature Attribute to `temperature`. The `flame` attribute
selects the raw flame field instead. Extinction and blackbody emission are
approximate. External OpenVDB uses density only. Directional skies and
mixed backgrounds can require a separate Blender process to sample the
World into an EXR. Animated drivers and ray-dependent shading may differ. Motion blur samples
four equally spaced times within the shutter, rounding samples per time up.
Use a flat shutter. Stateful solvers may need baked subframes.
