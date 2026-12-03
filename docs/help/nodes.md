NODES
Look up a node field with `vork help field node.font-size`. Type-specific fields
are flat siblings of `type`; type: node has only common fields.
`vork help text`, `vork help path`, `vork help mesh`, `vork help camera`, `vork help light` and
`vork help asset` list one type's fields; `vork help composition` lists the canvas's.
To label rendered frames in a 2D canvas, set images.plate.file to "frames/%04d.png"
and render.fps to the sequence frame rate. Draw a canvas-sized path with
fill {"image":"plate"}, then list the text nodes after it in nodes.
A canvas inside a canvas cannot set viewBox or preserveAspectRatio.
Worlds placed in a canvas use the scene's render.motion_blur and render.aovs and the selected render profile.
A world can use its AOVs in its compositor. The canvas receives the world's color picture.
Visibility per ray type is ANDed with ancestors. pass_index is inherited; otherwise IDs
are assigned stably in meta.json (0 = background).
Assets load .glb, .gltf and .fbx files. FBX animation stack names select clips. In asset.nodes and asset.materials, use:
- A full source path such as /Body/Head. Escape literal %, / and # in each name as %25, %2F and %23.
- A unique leaf name such as Head. An ambiguous name lists its candidate paths.
- #N for a glTF node or material index, or an FBX source ID.
- Name#N for same-name siblings. Their full paths include this suffix too.
For example, a glTF node override can use /Car/Wheel#3. An FBX material named Paint/Red
can use /Materials/Paint%2FRed. The * material binding sets all slots before specific overrides.
Set materials on an imported mesh node to change one part of an asset.
  {"type":"asset","file":"bottle.glb","nodes":{"Cap":{"materials":{"Paint":"blue"}}}}
Here blue is a scene material. Inline materials work too. The cap uses blue even if
another node uses the same mesh and Paint slot. Other nodes keep the asset-wide
binding or the file's material. A node's * binding includes unassigned primitives.
To change a child mesh, address it by its own node name.
In the scene, prefix an imported node's unique leaf name with the asset node's name and /,
for example car/Wheel. FBX leaves keep the escapes above. An unnamed node or repeated
leaf uses asset/#N, for example car/#73 for FBX source ID 73 or car/#3 for glTF index 3.
Use the scene name for node queries, targets and focus. Imported tracks take the asset
and the node key as separate path segments.
Inspect an asset with vork ask (vork help ask).
Imported joints are not target, focus or attachment addresses.
Keep even unselected glTF nodes acyclic; repair child references at the reported node index
or re-export.

<!-- all -->
glTF MASK and BLEND use the alpha channel of the base-color image with the
material factor and any vertex alpha. Some Poly Haven foliage glTF downloads
reference a JPEG and offer the opacity map separately. Pack that map into the
alpha channel of an RGBA PNG and update the base-color image reference.

Painted backdrops: disable visible_shadow; disable other ray visibility when the card should appear only to the camera.
FROM BLENDER
  Y-up: Blender (x,y,z) -> vork (x,z,-y). Euler is Blender XYZ order about vork axes; a Blender Z
  turn is vork Y. Lights and cameras aim local -Z, so identity is horizontal; aim with target.
  Quaternions are [x,y,z,w] (Blender: w,x,y,z). Key times are seconds; frames are 0-based
  (Blender frame f -> t=(f-1)/fps). Interpolation defaults to LINEAR; Blender-like ease is
  CUBICSPLINE with [t,v] keys.
  std/openpbr: glass tint is transmission_color and SSS colour is subsurface_color (base_color tints
  neither); specular_weight 1 = Blender Specular IOR Level 0.5; thin_film_thickness is micrometres.
  Path glass, including straight-through thin panes, sees the environment; opacity
  passthrough keeps the camera background. For Blender sky/sun see vork help lights.
  view_normal is camera space (Blender Normal: world space); motion
  is current-minus-previous with +Y down (Blender Vector: previous-minus-current).
