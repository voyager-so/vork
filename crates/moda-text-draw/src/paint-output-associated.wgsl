fn glyphOutput(paint: vec4f, coverage: f32) -> vec4f {
    return paint*coverage;
}
fn bitmapOutput(base: vec4f, light: vec3f, alpha: f32, opacity: f32) -> vec4f {
    return vec4f(base.rgb*base.a+light,alpha)*opacity;
}
