// #include "working-color.wgsl"

struct VectorPlacement {
  model: mat4x4<f32>,
  padding: vec2<f32>,
};
@group(0) @binding(4) var<storage, read> placements: array<VectorPlacement>;

struct DrawUniforms {
  placement: u32,
  color: vec4<f32>,
  params: vec4<f32>,   // x=zDepth, y=opacity, z=blur(px), w=stroke(px) — z/w solid analytic only
  pageClip: vec4<f32>, // x, y, w, h in world space
  // Node distort warp: rows of the local-px 3×3 homography. distort0.w is the
  // enabled flag (1 = warp); disabled draws carry identity rows.
  distort0: vec4<f32>,
  distort1: vec4<f32>,
  distort2: vec4<f32>,
};

// Warp a local-space position through the node's distort homography, returning the
// HOMOGENEOUS result (x·w, y·w, w). Callers keep w through the model/frame transforms
// (both are affine in xy with last row [0,0,0,1]) and let the hardware perspective
// divide + perspective-correct varying interpolation do the rest — this is what makes
// glyph-space (em) varyings exact per fragment across a warped quad. Validation only
// proves w > 0 inside the node's box; glyph geometry that overflows the box (bearings,
// descenders) could in principle cross the horizon (w ≤ 0) under an extreme warp and
// get hardware-clipped — accepted: plausible matrices keep the horizon far outside.
fn vectorWarpLocal(draw: DrawUniforms, local: vec2<f32>) -> vec3<f32> {
  if (draw.distort0.w < 0.5) {
    return vec3<f32>(local, 1.0);
  }
  let p = vec3<f32>(local, 1.0);
  return vec3<f32>(dot(draw.distort0.xyz, p), dot(draw.distort1.xyz, p), dot(draw.distort2.xyz, p));
}
// #include "frame-uniform.wgsl"
// #include "text-output.wgsl"
// #include "rect-clip.wgsl"
@group(0) @binding(1) var<storage, read> draws: array<DrawUniforms>;
// Quadratic outline segments: 3 control points per curve, em units (y-down, pen origin).
@group(0) @binding(2) var<storage, read> curvePoints: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> gradient: GradientUniforms;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(flat) clip: vec4<f32>,
  @location(1) em: vec2<f32>,
  @location(2) @interpolate(flat) curveRange: vec2<u32>, // firstCurve, curveCount
  @location(3) local: vec2<f32>,
  @location(5) @interpolate(flat) operation: u32,
  @location(4) @interpolate(flat) glyphOpacity: f32, // KineticText per-glyph opacity
};


// #include "vector-text-quad.wgsl"

@vertex fn vs(
  @builtin(vertex_index) vertexIndex: u32,
  @location(1) pen: vec2<f32>,         // local-space pen position (x, baselineY)
  @location(2) fontSizePx: f32,
  @location(3) emBox: vec4<f32>,       // padded glyph bounds in em units
  @location(4) curveRange: vec2<u32>,
  @location(5) glyphLin: vec4<f32>,    // KineticText per-glyph 2×2 [a,c,b,d]
  @location(6) glyphOff: vec2<f32>,    // KineticText per-glyph px offset
  @location(7) glyphOpacity: f32,      // KineticText per-glyph opacity
  @location(8) localAaPx: f32,
) -> VSOut {
  let operation = vertexIndex / 6u;
  let draw = draws[operation];
  let corner = quadCorners[vertexIndex % 6u];
  let vertex = glyphVertex(corner, pen, emBox, fontSizePx, glyphLin, glyphOff, localAaPx);
  let local = vertex.local;
  let h = vectorWarpLocal(draw, local);
  let world = placements[draw.placement].model * vec4<f32>(h.xy, 0.0, h.z);
  var o: VSOut;
  o.operation = operation;
  o.pos = frameUniforms.viewProjection * world;
  o.pos.z = draw.params.x * h.z; // hardware divide restores params.x
  o.clip = projectRectClip(draw.pageClip);
  o.em = vertex.em;
  o.curveRange = curveRange;
  o.local = local;
  o.glyphOpacity = glyphOpacity;
  return o;
}

// #include "vector-text-coverage.wgsl"

@group(0) @binding(5) var<storage, read> gradientWords: array<f32>;

fn gradientWord(word: u32) -> f32 {
  return gradientWords[word];
}

// #include "gradient-stops.wgsl"
// #include "gradient-space.wgsl"
// #include "gradient-geometry.wgsl"

struct GradientUniforms {
  textBounds: vec4<f32>,     // x, y, width, height in local space
  gradientParams: vec4<f32>, // linear: startX, startY, endX, endY; radial: centerX, centerY, radiusX, radiusY (0-100 %)
  gradientConfig: vec4<f32>, // x=unused, y=fillType (1=linear, 2=radial), z=rotation(rad), w=flags (include/gradient-space.wgsl)
  stopRange: vec2<u32>,
};

fn vectorGradientFillColor(localPos: vec2<f32>, fallback: vec4<f32>) -> vec4<f32> {
  let config = gradient.gradientConfig;
  let range = gradient.stopRange;
  if ((config.y == 1.0 || config.y == 2.0) && range.y > 0u) {
    let bounds = gradient.textBounds;
    let params = gradient.gradientParams;
    let t = gradientBoxT(localPos - bounds.xy, bounds.zw, config.y, params.xy, params.zw, config.z);
    return interpolateGradient(t, range, config.w);
  }
  return fallback;
}

@fragment fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let draw = draws[in.operation];
  // Pixel footprint in em units (derivatives must be computed before any discard).
  let footprint = max(fwidth(in.em), vec2<f32>(1e-6));
  let invDiameter = 1.0 / footprint;

  if (outsideRectClip(in.pos.xy, in.clip)) {
    discard;
  }

  let coverage = vectorGlyphCoverage(in.curveRange.x, in.curveRange.y, in.em, invDiameter);
  if (coverage < 0.004) {
    discard;
  }
  let fillColor = gsDither(vectorGradientFillColor(in.local, draw.color), in.pos.xy, gradient.gradientConfig.w);
  // KineticText: per-glyph opacity (1.0 for static text). The gradient
  // is node-space — the glyph slides across the fixed fill via its transformed
  // local position, sampling different colors — so only alpha gains the glyph term.
  let alpha = fillColor.a * draw.params.y * in.glyphOpacity * coverage;
  return nativeTextOutput(workingRgb(fillColor.rgb), alpha);
}
