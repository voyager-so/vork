CANVAS PAINT
Set fill or stroke to {"material":"cloth"} to shade the covered part of a 2D path or text run.
An inline material such as {"material":{"program":"bands","inputs":{"cut":0.6}}}
also works. A plain string selects a CSS paint. Named materials can share a program
and supply different values. Animate a field with ["materials","cloth","inputs","cut"].

CSS gradients support any number of colour stops. Two stops at the same position make a hard edge.

Declare programs in scene.programs (vork help programs).
See `vork help std --all` for `std.procedurals` (noise and patterns) and `std/bloom` (compositor bloom).

Return premultiplied RGBA in the canvas working encoding. The renderer applies
coverage, fill or stroke opacity, masks and node opacity. If the program returns NaN or
infinity inside its own antialiased fill or stroke coverage, rendering refuses the frame
(exit 3) and names the program and node. Later masks, clips, filters and opacity do
not hide the error. A path used as a painted mask is checked at the same picture samples as a visible path. Neighbour samples used only for derivatives do not report errors. A material can supply numeric and image inputs.

c.position is the local SVG position in pixels before placement, with Y increasing down.
c.uv measures that position against the untransformed fill bounds. On a stroke it
can extend outside [0,1]. A zero-size axis gives 0.5. c.time is local seconds.
On path strokes, c.stroke_uv.x follows centreline distance from 0 to 1 on each subpath,
including through dash gaps. Caps beyond an open subpath's endpoints hold the
endpoint value (0 or 1). A closed subpath wraps from 1 to 0 at its start.
c.stroke_uv.y is 0 on the left edge and 1 on the right edge, walking in path direction.
On fills both components are zero. Use fwidth for antialiased bands inside the shape.

See examples/motion-graphics/path-paint/scene.json for a cel band on a jacket
and a tapered cheek line.


For text, c.position spans the laid-out text in local pixels and c.uv spans its box.
c.glyph_box is the grapheme ink rectangle (left, top, right, bottom). c.glyph_uv
measures position against that rectangle. c.glyph_index counts Unicode grapheme
clusters from zero. c.glyph_count counts graphemes in the laid-out text, excluding
newlines. c.line_index, c.index_in_line and c.run_index identify the wrapped line, grapheme within that
line and authored run. Addressing individual graphemes separates ligatures.
Strokes on complex-script or right-to-left text are refused.
Intrinsic-color emoji retain their RGB and take the fill paint's alpha.

Declare an Image field and bind it with {"image":"plate"} in the material inputs.
Return sample(i.plate, c.uv, c) to pass its associated RGBA through. Paint samples
in the canvas working encoding, using the image's wrap and filter settings.
Minification uses the UV footprint and associated-color mipmaps. File images can be stills, movies or frame sequences. Material and direct image paints follow the same footage clock.

Bitmap text evaluates each run’s brush at the source texel centres, composites the runs in painter order, then filters the resulting picture. Bitmap derivatives use neighbouring source texels and the glyph placement to express the result per picture pixel.
