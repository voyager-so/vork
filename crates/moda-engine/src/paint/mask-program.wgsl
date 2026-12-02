struct MaskPaintVertex {
    @builtin(position) pixel: vec4f,
    @location(0) world: vec2f,
    @location(1) local: vec2f,
    @location(2) strokeUV: vec2f,
    @location(3) @interpolate(flat) crossesSeam: u32,
}
fn maskPaintVertex(input: VSIn, strokeUV: vec2f) -> MaskPaintVertex {
    let v = maskVertex(input);
    return MaskPaintVertex(v.position, v.worldPos, v.localPos, strokeUV, u32(strokeUV.x < 0.));
}
@vertex fn vs_paint(input: VSIn) -> MaskPaintVertex {
    return maskPaintVertex(input, vec2f(0));
}
@vertex fn vs_stroke_paint(input: VSIn, @location(1) strokeUV: vec2f) -> MaskPaintVertex {
    return maskPaintVertex(input, strokeUV);
}
struct PicturePaintContext { program: vec4u, bounds: vec4f, crossesSeam: bool }
fn evaluatePicturePaint(at: vec4f, ctx: PicturePaintContext) -> vec4f {
    let p = ctx.program;
    return evaluatePathPaint(at.xy, ctx.bounds, at.zw, ctx.crossesSeam, p.w != 0u, p.y, p.x);
}
@fragment fn fs_paint(v: MaskPaintVertex) -> @location(0) vec4f {
    let p = globals.program;
    let paint = samplePicturePaint(v.pixel.xy, globals.pictureFromAtlas, vec4f(v.local, v.strokeUV), PicturePaintContext(p, globals.gradBounds, v.crossesSeam != 0u));
    let ancestor = maskAncestor(v.world);
    if ancestor <= 0. || globals.color.a <= 0. { discard; }
    if paint.a <= 0. { discard; }
    return maskCoverage(vec4f(workingToSrgb(paint.rgb / paint.a), globals.color.a * paint.a), ancestor);
}
