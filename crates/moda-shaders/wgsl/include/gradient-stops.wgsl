// Matches moda_scene::paint::PackedGradientStop: offset, then straight RGBA.
fn gradientOffset(base: u32, i: u32) -> f32 {
  return gradientWord(base + i * 5u);
}

fn gradientColorAt(base: u32, i: u32) -> vec4<f32> {
  let word = base + i * 5u + 1u;
  return vec4<f32>(gradientWord(word), gradientWord(word + 1u),
                  gradientWord(word + 2u), gradientWord(word + 3u));
}

struct GradientInterval {
  upper: u32,
  fraction: f32,
}

// Inside the endpoints, bracket the position by the last stop below it and
// the first stop at or above it. This keeps the pair distinct and preserves
// the authored order of coincident stops.
fn gradientInterval(base: u32, count: u32, position: f32, first: f32, last: f32) -> GradientInterval {
  var lower = 0u;
  var upper = count - 1u;
  var left = first;
  var right = last;
  while (upper - lower > 1u) {
    let mid = lower + (upper - lower) / 2u;
    let offset = gradientOffset(base, mid);
    if (position <= offset) {
      upper = mid;
      right = offset;
    } else {
      lower = mid;
      left = offset;
    }
  }
  return GradientInterval(upper, (position - left) / (right - left));
}

fn gradientMixAlpha(a: f32, b: f32, t: f32) -> f32 {
  // Keep a constant alpha exact, including opaque ramps under fused arithmetic.
  return select(mix(a, b, t), a, a == b);
}
