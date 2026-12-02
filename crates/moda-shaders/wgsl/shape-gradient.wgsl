// #include "working-color.wgsl"
// Common constants

// Shader constants
const AA_PIXEL_EXPANSION: f32 = 0.5;
const MIN_BLUR_RADIUS: f32 = 0.01;
const MIN_GRADIENT_STOP_DIFF: f32 = 0.0001;


// Common color utilities

// Premultiply RGB by alpha for correct blending with premultiplied alpha mode
fn premultiplyAlpha(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(color.rgb * color.a, color.a);
}

// Convert from sRGB to linear color space
fn srgbToLinear(srgb: vec3<f32>) -> vec3<f32> {
    return pow(srgb, vec3<f32>(2.2));
}

// Convert from linear to sRGB color space
fn linearToSrgb(linear: vec3<f32>) -> vec3<f32> {
    return pow(linear, vec3<f32>(1.0 / 2.2));
}

// Luminance calculation using standard weights
fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.299, 0.587, 0.114));
}

// Desaturate a color by a given amount (0 = full color, 1 = grayscale)
fn desaturate(color: vec3<f32>, amount: f32) -> vec3<f32> {
    let gray = vec3<f32>(luminance(color));
    return mix(color, gray, amount);
}

// Apply opacity to a color (non-premultiplied)
fn applyOpacity(color: vec4<f32>, opacity: f32) -> vec4<f32> {
    return vec4<f32>(color.rgb, color.a * opacity);
}

// Blend two colors using normal blend mode
fn blendNormal(base: vec4<f32>, blend: vec4<f32>) -> vec4<f32> {
    let alpha = blend.a + base.a * (1.0 - blend.a);
    let rgb = (blend.rgb * blend.a + base.rgb * base.a * (1.0 - blend.a)) / alpha;
    return vec4<f32>(rgb, alpha);
}


@group(1) @binding(1) var<storage, read> gradientWords: array<f32>;

fn gradientWord(word: u32) -> f32 {
  return gradientWords[word];
}

// #include "gradient-stops.wgsl"
// #include "gradient-space.wgsl"

// Main shader code

// #include "frame-uniform.wgsl"
// #include "rect-clip.wgsl"

      struct GradientShapeData {
        model: mat4x4<f32>,
        color: vec4<f32>,         // r, g, b, opacity
        dimensions: vec4<f32>,    // width, height, depth, shapeType
        cornerRadii: vec4<f32>,   // tl,tr,br,bl (rect) or radiusX,radiusY,0,0 (ellipse)
        gradientStart: vec2<f32>,
        gradientEnd: vec2<f32>,
        gradientMeta: vec4<f32>,  // fillType, unused, gradientRotation, flags (space + 8 × dither: include/gradient-space.wgsl)
        stopRange: vec2<u32>,
        pageClipBounds: vec4<f32>,
        innerShadowColor: vec4<f32>,  // rgb + combined alpha (0 => no inner shadow)
        innerShadowParams: vec4<f32>, // offsetX, offsetY, blur, spread (shape-local px)
        strokeColor: vec4<f32>,       // rgb (straight) + combined alpha (0 => no stroke)
        strokeParams: vec4<f32>,      // width, alignCode (0=center,1=inside,2=outside), 0, 0
      }

      @group(1) @binding(0) var<storage, read> shapes: array<GradientShapeData>;

      struct VSOut {
        @builtin(position) position: vec4<f32>,
        @location(1) localPos: vec2<f32>,
        @location(2) @interpolate(flat) clip: vec4<f32>,
        @location(3) @interpolate(flat) size: vec2<f32>,
        @location(4) @interpolate(flat) radii: vec4<f32>,
        @location(5) @interpolate(flat) shapeType: f32,
        @location(6) @interpolate(flat) instanceId: u32,
      }

      fn sdRoundedBox(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>) -> f32 {
        let r = select(
          select(radii.w, radii.z, p.x > 0.0),
          select(radii.x, radii.y, p.x > 0.0),
          p.y < 0.0
        );
        let q = abs(p) - size + r;
        return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - r;
      }

      // Unit gradient of sdRoundedBox at p, in local units. The field is only piecewise smooth: inside the box it is
      // max(q.x, q.y), whose gradient flips between the two axes along each corner's diagonal. fwidth(dist) over a
      // 2x2 pixel quad that straddles that diagonal adds BOTH axes' differences, twice a pixel at a square corner, so
      // a corner pixel whose quad reached outside the shape came out 3/4 covered (alpha 191).
      fn sdRoundedBoxGradient(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>) -> vec2<f32> {
        let r = select(
          select(radii.w, radii.z, p.x > 0.0),
          select(radii.x, radii.y, p.x > 0.0),
          p.y < 0.0
        );
        let q = abs(p) - size + r;
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
        if (q.x > 0.0 || q.y > 0.0) {
          return s * normalize(max(q, vec2<f32>(0.0)));
        }
        return s * select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), q.x > q.y);
      }

      // One device pixel in the SDF's units, as fwidth(dist) measures it where the field is smooth
      // (|d·dx| + |d·dy| for the gradient d), but from the analytic gradient for a rectangle, so the
      // flip at its corners does not double it. Ellipses keep fwidth(dist) (their field is smooth).
      fn sdfEdgeWidth(fw: f32, p: vec2<f32>, dpx: vec2<f32>, dpy: vec2<f32>, size: vec2<f32>, radii: vec4<f32>, shapeType: f32) -> f32 {
        let g = sdRoundedBoxGradient(p, size, radii);
        return select(fw, abs(dot(g, dpx)) + abs(dot(g, dpy)), shapeType < 0.5);
      }

      fn sdEllipse(p: vec2<f32>, r: vec2<f32>) -> f32 {
        if (r.x < 0.0001 || r.y < 0.0001) { return 1.0; }
        let k0 = length(p / r);
        let k1 = length(p / (r * r));
        if (k1 < 0.0001) { return -min(r.x, r.y); }
        return k0 * (k0 - 1.0) / k1;
      }

      fn sdShape(p: vec2<f32>, size: vec2<f32>, radii: vec4<f32>, shapeType: f32) -> f32 {
        if (shapeType < 0.5) {
          return sdRoundedBox(p, size, radii);
        } else {
          return sdEllipse(p, vec2<f32>(radii.x, radii.y));
        }
      }

      // How far the stroke band reaches OUTSIDE the shape geometry, so
      // the vertex shader can grow the quad to contain it. center => width/2,
      // outside => width, inside => 0; 0 when there is no stroke (strokeColor.a
      // == 0), leaving the fill quad unchanged.
      fn strokeOutsetExtent(strokeColor: vec4<f32>, strokeParams: vec4<f32>) -> f32 {
        if (strokeColor.a <= 0.0 || strokeParams.x <= 0.0) {
          return 0.0;
        }
        let alignCode = strokeParams.y;
        if (alignCode > 1.5) {
          return strokeParams.x;        // outside
        } else if (alignCode > 0.5) {
          return 0.0;                   // inside
        }
        return strokeParams.x * 0.5;    // center
      }

      // Signed distance to the stroke RING (negative inside the band).
      // d = signed distance to the shape; h = strokeWidth/2. center => abs(d) - h,
      // inside => abs(d + h) - h, outside => abs(d - h) - h. For ellipses the band
      // rides sdEllipse's near-boundary approximation (same field the fill/inner
      // shadow use), so a wide stroke on a very eccentric ellipse can vary slightly
      // in width — acceptable per the golden gate.
      fn strokeRingDistance(d: f32, strokeParams: vec4<f32>) -> f32 {
        let h = strokeParams.x * 0.5;
        let alignCode = strokeParams.y;
        var alignOffset = 0.0;          // center
        if (alignCode > 1.5) {
          alignOffset = -h;             // outside
        } else if (alignCode > 0.5) {
          alignOffset = h;              // inside
        }
        return abs(d + alignOffset) - h;
      }

// Box-filter edge coverage in [0,1]: 1 at half a pixel inside the silhouette,
// 0.5 on the edge, 0 at half a pixel outside. edgeWidth is fwidth(dist) —
// one device pixel expressed in the SDF's units.
fn sdfCoverage(dist: f32, edgeWidth: f32) -> f32 {
  return clamp(0.5 - dist / max(edgeWidth, 1e-6), 0.0, 1.0);
}


      
// #include "shape-inset-shadow.wgsl"

// Composite the inner shadow over a straight-alpha fill rgb and return the new rgb.
// innerColor: rgb = shadow color, a = innerShadowOpacity (NOT multiplied by node
//             opacity — node opacity is applied once by the host via the body/final
//             alpha). When a <= 0 there is no inner shadow and the fill is returned unchanged.
// innerParams: (offsetX, offsetY, blur, spread) in shape-local pixels.
// pixelLocal: one device pixel in shape-local units (fwidth of the SDF), which widens sigma
//             so a hard (blur 0) inner shadow keeps an anti-aliased edge.
fn applyInnerShadow(
  fillRgb: vec3<f32>,
  innerColor: vec4<f32>,
  innerParams: vec4<f32>,
  localPos: vec2<f32>,
  size: vec2<f32>,
  radii: vec4<f32>,
  shapeType: f32,
  pixelLocal: f32
) -> vec3<f32> {
  if (innerColor.a <= 0.0) {
    return fillRgb;
  }
  let isEllipse = shapeType >= 0.5;
  let spread = innerParams.w;
  // The caster: the silhouette shrunk by the spread (a rounded corner r → max(0, r − spread),
  // a square corner stays square; ellipse radii − spread).
  var casterSize = size - vec2<f32>(spread);
  var casterRadii: vec4<f32>;
  if (isEllipse) {
    casterRadii = vec4<f32>(radii.xy - vec2<f32>(spread), 0.0, 0.0);
  } else {
    let shrunk = select(vec4<f32>(0.0), max(radii - vec4<f32>(spread), vec4<f32>(0.0)), radii > vec4<f32>(0.0));
    casterRadii = min(shrunk, vec4<f32>(max(min(casterSize.x, casterSize.y), 0.0)));
  }
  let sigma = sqrt(0.25 * innerParams.z * innerParams.z + 0.09 * pixelLocal * pixelLocal) + 1e-6;
  let caster = insetGaussianShape(localPos - innerParams.xy, casterSize, casterRadii, isEllipse, sigma);
  let strength = clamp(innerColor.a * (1.0 - caster), 0.0, 1.0);
  return mix(fillRgb, innerColor.rgb, strength);
}


      
// #include "gradient-geometry.wgsl"
// #include "gradient-fill.wgsl"

      @vertex
      fn vertexMain(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
        var out: VSOut;
        let s = shapes[iid];

        var pos: vec2<f32>;
        switch(vid) {
          case 0u: { pos = vec2<f32>(-1.0, -1.0); }
          case 1u: { pos = vec2<f32>( 1.0, -1.0); }
          case 2u: { pos = vec2<f32>(-1.0,  1.0); }
          case 3u: { pos = vec2<f32>(-1.0,  1.0); }
          case 4u: { pos = vec2<f32>( 1.0, -1.0); }
          default: { pos = vec2<f32>( 1.0,  1.0); }
        }

        let halfSize = 0.5 * s.dimensions.xy;
        // Grow the quad outward by the stroke's outset so an outer/
        // center stroke band is not clipped (inside-aligned and unstroked bodies
        // grow by 0, leaving the fill quad unchanged).
        let strokeExtend = strokeOutsetExtent(s.strokeColor, s.strokeParams);
        let grownHalf = halfSize + vec2<f32>(strokeExtend);
        let anchored = pos * grownHalf + halfSize;
        let localPos = anchored - halfSize;

        let local = vec4<f32>(anchored, 0.0, 1.0);
        let world = s.model * local;
        var clip = frameUniforms.viewProjection * world;
        clip.z = s.dimensions.z;
        out.position = clip;
        out.clip = projectRectClip(s.pageClipBounds);
        out.localPos = localPos;
        out.size = halfSize;
        out.radii = s.cornerRadii;
        out.shapeType = s.dimensions.w;
        out.instanceId = iid;

        return out;
      }

      fn sampleGradientColor(inp: VSOut) -> vec4<f32> {
        let s = shapes[inp.instanceId];

        if (outsideRectClip(inp.position.xy, inp.clip)) {
          discard;
        }

        let dist = sdShape(inp.localPos, inp.size, inp.radii, inp.shapeType);
        // fwidth() must run in uniform control flow; derive the edge width and
        // both coverages before the stroke composite (no data-dependent branch).
        let aa = sdfEdgeWidth(fwidth(dist), inp.localPos, dpdx(inp.localPos), dpdy(inp.localPos), inp.size, inp.radii, inp.shapeType);
        let sdfAlpha = sdfCoverage(dist, aa);

        let width = s.dimensions.x;
        let height = s.dimensions.y;
        let halfSize = 0.5 * vec2<f32>(width, height);
        let fillType = s.gradientMeta.x;
        let gradRotation = s.gradientMeta.z;

        let gradColorRaw = applyGradient(
          inp.localPos,
          halfSize,
          width,
          height,
          fillType,
          s.gradientStart,
          s.gradientEnd,
          gradRotation,
          s.stopRange,
          s.gradientMeta.w
        );
        let gradColor = gsDither(gradColorRaw, inp.position.xy, s.gradientMeta.w);

        // Composite the inner (inset) shadow over the gradient fill (rgb only).
        // No-op when the inner shadow color alpha is 0.
        let fillRgb = applyInnerShadow(
          workingRgb(gradColor.rgb), vec4<f32>(workingRgb(s.innerShadowColor.rgb), s.innerShadowColor.a), s.innerShadowParams,
          inp.localPos, inp.size, inp.radii, inp.shapeType, aa
        );
        // Straight fill alpha = gradient stop alpha × node opacity × SDF coverage.
        let fillAlpha = gradColor.a * s.color.a * sdfAlpha;

        // Solid stroke ring composited OVER the gradient fill. The
        // strokeAlpha == 0 select returns the fill rgb directly (no division), so
        // an unstroked gradient body is byte-identical to the pre-stroke path.
        let strokeDist = strokeRingDistance(dist, s.strokeParams);
        let strokeCoverage = sdfCoverage(strokeDist, aa);
        let strokeAlpha = s.strokeColor.a * strokeCoverage;
        let outAlpha = strokeAlpha + fillAlpha * (1.0 - strokeAlpha);

        if (outAlpha <= 0.001) {
          discard;
        }

        // Straight "stroke over fill"; the premul/A2C entries format from this.
        let outRgb = select(
          (workingRgb(s.strokeColor.rgb) * strokeAlpha + fillRgb * fillAlpha * (1.0 - strokeAlpha)) / outAlpha,
          fillRgb,
          strokeAlpha <= 0.0
        );
        return vec4<f32>(outRgb, outAlpha);
      }

      @fragment
      fn fragmentMainPremul(inp: VSOut) -> @location(0) vec4<f32> {
        return premultiplyAlpha(sampleGradientColor(inp));
      }

      @fragment
      fn fragmentMainA2C(inp: VSOut) -> @location(0) vec4<f32> {
        let color = sampleGradientColor(inp);
        return vec4<f32>(color.rgb, color.a);
      }
