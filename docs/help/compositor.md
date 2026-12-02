COMPOSITOR
composition.compositor is ordered material-name|{material,name?,resolution?};
material may be inline. The last image is output. Use images.<name>.composition.compositor
for a capture. Worlds and canvases run their graphs before their views.
See `vork help std --all` for `std/bloom` (compositor bloom) and `std.procedurals` (noise and patterns).
On a named group, "composition":{"space":"2d","compositor":["outline"]} draws
the children over transparent black on a local grid the size of render.resolution.
The graph sees the assembled children, including child filters. The parent places
the result once, applying the group's filter, clip, mask, opacity and blend in
painter order. Upper siblings draw over it. Nodes keep their names, animation
clocks and sound routing across a group compositor. The shader context follows
the group's local clock. Scene-owned material keys follow scene time. Use an alpha or luminance mask to
read a group's effected pixels. A vector clip needs shape geometry.
The group resolves antialiasing before parent blending. Overlapping edges can
change with an identity graph, and rotating the result resamples its pixels.
See examples/motion-graphics/group-outline/scene.json for an exterior outline.
resolution: [width,height] or positive output scale (floor, min 1); default output
size. Last image is resampled to output size.
Bindings: {step:earlier-name}, {image:name}, {channel:color|depth|view_normal|object_index|motion|shadow_catcher}, {aov:name}.
Step names are graph-local. No temporal history.
Canvas accepts only channel color, no AOV or rendered-image input. Camera fields
are identity/zero and ctx.samples is 1. Canvas images are premultiplied in
composition.color_space, including file inputs. Default sRGB uses code values;
decode for linear maths.
Channels read raw values. First visible hit: depth .x in view-axis metres
(background 1e10), view_normal .xyz signed camera-space unit vector with authored
smoothing (background 0), object_index .x numeric ID (background 0).
motion .xy is current minus previous in pixels, +Y down.
<!-- all -->
float4 composite(CompositeContext, Inputs) returns premultiplied RGBA in working
encoding (scene-linear for worlds). A non-finite result refuses the frame.
File/video samples are premultiplied before filtering. Runs after shutter
accumulation/denoising or canvas drawing, before the view.
compositor_sample(uv) reads the previous result (first: beauty or canvas picture).
compositor_sample(image,uv): clamped bilinear; compositor_load(image,int2):
clamped pixel; compositor_size(image): pixels; compositor_size(): previous size.
UV origin is top-left; ctx.size is working extent.
