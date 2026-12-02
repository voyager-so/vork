fn applyGradient(
  localPos: vec2<f32>,
  halfSize: vec2<f32>,
  width: f32,
  height: f32,
  fillType: f32,
  start: vec2<f32>,
  end: vec2<f32>,
  rotation: f32,
  stopRange: vec2<u32>,
  flags: f32
) -> vec4<f32> {
  let t = gradientBoxT(localPos + halfSize, vec2<f32>(width, height), fillType, start, end, rotation);
  return interpolateGradient(t, stopRange, flags);
}
