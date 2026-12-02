// Position and size are in the node's local units, measured from the gradient box's origin.
fn gradientBoxT(
  position: vec2<f32>,
  size: vec2<f32>,
  fillType: f32,
  start: vec2<f32>,
  end: vec2<f32>,
  rotation: f32
) -> f32 {
  // Handles may lie outside the box. Keep the host's MAX_POINT_PERCENTAGE limit.
  let startLocal = (clamp(start, vec2<f32>(-100000.0), vec2<f32>(100000.0)) * 0.01) * size;
  let relative = position - startLocal;
  if (fillType == 1.0) {
    let endLocal = (clamp(end, vec2<f32>(-100000.0), vec2<f32>(100000.0)) * 0.01) * size;
    let axis = endLocal - startLocal;
    let scale = max(abs(axis.x), abs(axis.y));
    if (scale == 0.0) { return 0.0; }
    // Scale one factor in the projection so a small axis does not square to zero.
    let direction = axis / scale;
    return dot(relative, direction) / dot(axis, direction);
  }
  if (fillType == 3.0) {
    // Zero points up and the sweep increases clockwise in screen space.
    let angle = atan2(relative.x, -relative.y) - rotation;
    return fract(angle / 6.28318530717958647692);
  }
  if (fillType == 2.0 || fillType == 4.0) {
    let c = cos(-rotation);
    let s = sin(-rotation);
    let rotated = vec2<f32>(relative.x * c - relative.y * s, relative.x * s + relative.y * c);
    // The smallest normal f32 keeps a collapsed radius safe to divide by.
    let radii = max(vec2<f32>(1.17549435e-38), (min(vec2<f32>(100000.0), end) * 0.01) * size);
    let normalized = rotated / radii;
    if (fillType == 4.0) { return abs(normalized.x) + abs(normalized.y); }
    return length(normalized);
  }
  return 0.0;
}
