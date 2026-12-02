// Most native glyph pipelines take straight RGB at the blend unit. When the
// attachment takes an associated source, combine the same RGB and alpha here.
override associateTextSource: bool = false;
fn nativeTextOutput(rgb: vec3f, alpha: f32) -> vec4f {
    return vec4f(select(rgb, rgb*alpha, associateTextSource), alpha);
}
