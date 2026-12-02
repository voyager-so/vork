struct PicturePaintContext {
    size: vec2f, ink: vec4f, indices: vec4u, run: u32, clock: u32, inputs: u32,
}
fn evaluatePicturePaint(at: vec4f, ctx: PicturePaintContext) -> vec4f {
    return evaluateTextPaint(at.xy, ctx.size, ctx.ink, ctx.indices, ctx.run, ctx.clock, ctx.inputs);
}
