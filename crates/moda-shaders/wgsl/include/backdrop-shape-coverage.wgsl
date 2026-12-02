  // Arbitrary-shape coverage path (shapeType == 2). Star / polygon / path
  // silhouettes can't be expressed as an analytic SDF, so the renderer
  // tessellates the fill into a coverage texture and the shaders read the
  // shape's (alpha, normal, distance) from it instead of sdShape:
  //   - sharpTex  : 1-bit-ish silhouette; .r is coverage, used directly as alpha
  //                 (and for masking in the composite). Confines every effect to
  //                 the outline + corner radius.
  //   - fieldTex  : a Gaussian-blurred copy of the silhouette (blur radius ~ glass
  //                 depth). Its smooth ramp yields the edge normal (gradient) and
  //                 an inside-distance proxy for the glass refraction / rim /
  //                 dispersion bands. A blurred binary mask has gradient magnitude
  //                 ~1/pixel near the edge, so (coverage - 0.5) is ≈ the signed
  //                 distance there — an approximation, but monotonic and
  //                 edge-anchored, which is what the band math needs.
  // needsField is false for blur / pixelate / dither (alpha-only); the gradient
  // taps are skipped so the common case stays cheap.
  struct ShapeFieldSample {
    alpha: f32,
    normal: vec2<f32>,
    distance: f32,
  };

  fn sampleShapeCoverage(
    sharpTex: texture_2d<f32>,
    fieldTex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    depthPx: f32,
    needsField: bool
  ) -> ShapeFieldSample {
    var out: ShapeFieldSample;
    out.alpha = clamp(textureSampleLevel(sharpTex, samp, uv, 0.0).r, 0.0, 1.0);
    out.normal = vec2<f32>(0.0, 0.0);
    out.distance = 0.0;
    if (!needsField) {
      return out;
    }
    let dims = max(vec2<f32>(textureDimensions(fieldTex)), vec2<f32>(1.0));
    let texel = vec2<f32>(1.0) / dims;
    let c = textureSampleLevel(fieldTex, samp, uv, 0.0).r;
    let cx1 = textureSampleLevel(fieldTex, samp, uv + vec2<f32>(texel.x, 0.0), 0.0).r;
    let cx0 = textureSampleLevel(fieldTex, samp, uv - vec2<f32>(texel.x, 0.0), 0.0).r;
    let cy1 = textureSampleLevel(fieldTex, samp, uv + vec2<f32>(0.0, texel.y), 0.0).r;
    let cy0 = textureSampleLevel(fieldTex, samp, uv - vec2<f32>(0.0, texel.y), 0.0).r;
    // Gradient of the blurred coverage points inward (toward higher coverage);
    // sdShape's normal points outward, so negate to match that convention.
    let grad = vec2<f32>(cx1 - cx0, cy1 - cy0);
    let gradLen = length(grad);
    if (gradLen > 1e-5) {
      out.normal = -grad / gradLen;
    }
    // Inside-distance proxy: blurred coverage crosses ~0.5 at the true edge and
    // ramps to 1 deep inside. Encode as a negative distance so edgeFactor()'s
    // max(-distance, 0) recovers the inside depth unchanged.
    let insideDist = clamp((c - 0.5) * 2.0, 0.0, 1.0) * max(depthPx, 1.0);
    out.distance = -insideDist;
    return out;
  }
