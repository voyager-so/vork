// The normalized blend unit rounds its inputs before multiplying. Supply the
// native brush and alpha for its bounded term. Light outside straight RGBA8
// is already associated and needs unit weight. Destination attenuation always
// uses the real covered alpha, independently of the three source weights.
struct GlyphOutput {
    @location(0) @blend_src(0) color: vec4f,
    @location(0) @blend_src(1) weight: vec4f,
}
fn bitmapOutput(base: vec4f, light: vec3f, alpha: f32, opacity: f32) -> GlyphOutput {
    let weight = base.a*opacity;
    let extended = light!=vec3f(0);
    return GlyphOutput(vec4f(select(base.rgb,(base.rgb*base.a+light)*opacity,extended),alpha*opacity),
        vec4f(select(vec3f(weight),vec3f(1),extended),1));
}
fn glyphOutput(paint: vec4f, coverage: f32) -> GlyphOutput {
    let bounded = clamp(paint.rgb,vec3f(0),vec3f(paint.a));
    let base = vec4f(bounded/select(1.,paint.a,paint.a>0.),paint.a);
    return bitmapOutput(base,paint.rgb-bounded,paint.a,coverage);
}
