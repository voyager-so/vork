// Mathematical constants
const INVERSE_SQRT_2: f32 = 0.7071067811865476;

// Inner (inset) shadow, CSS / Figma semantics: the complement of the silhouette shrunk
// by the spread and moved by the offset, blurred with a Gaussian of sigma = blur / 2, over
// the fill. The blur is evaluated exactly per silhouette row (a difference of erfs) and
// summed over the rows within 4 sigma (Evan Wallace, "Fast rounded rectangle shadows") —
// the same evaluation as the path-shadow lane, so both lanes agree.
const INSET_SHADOW_ROWS: i32 = 12;

fn insetErf2(x: vec2<f32>) -> vec2<f32> {
  let s = sign(x);
  let a = abs(x);
  var y = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
  y = y * y;
  return s - s / (y * y);
}

// The shape (half size `size`, radii tl/tr/br/bl — or radii.xy = (rx, ry) for an ellipse)
// convolved with a Gaussian of `sigma`, at `p`.
fn insetGaussianShape(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>, isEllipse: bool, sigma: f32) -> f32 {
  let halfW = select(size.x, radii.x, isEllipse);
  let halfH = select(size.y, radii.y, isEllipse);
  if (halfW <= 0.0 || halfH <= 0.0) {
    return 0.0;
  }
  let lo = clamp(-4.0 * sigma, p.y - halfH, p.y + halfH);
  let hi = clamp(4.0 * sigma, p.y - halfH, p.y + halfH);
  let stepK = (hi - lo) / f32(INSET_SHADOW_ROWS);
  let invS = INVERSE_SQRT_2 / sigma;
  let norm = 1.0 / (2.5066282746 * sigma);
  var total = 0.0;
  var k = lo + 0.5 * stepK;
  for (var i = 0; i < INSET_SHADOW_ROWS; i++) {
    let rowY = p.y - k;
    var e: vec2<f32>;
    if (isEllipse) {
      let t = rowY / halfH;
      let w = halfW * sqrt(max(0.0, 1.0 - t * t));
      e = vec2<f32>(w, w);
    } else {
      let rl = select(radii.w, radii.x, rowY < 0.0);
      let rr = select(radii.z, radii.y, rowY < 0.0);
      let dl = max(abs(rowY) - (size.y - rl), 0.0);
      let dr = max(abs(rowY) - (size.y - rr), 0.0);
      e = vec2<f32>(size.x - rl + sqrt(max(0.0, rl * rl - dl * dl)), size.x - rr + sqrt(max(0.0, rr * rr - dr * dr)));
    }
    let span = 0.5 * insetErf2(vec2<f32>(p.x + e.x, p.x - e.y) * invS);
    total += (span.x - span.y) * exp(-0.5 * k * k / (sigma * sigma)) * norm * stepK;
    k += stepK;
  }
  return clamp(total, 0.0, 1.0);
}
