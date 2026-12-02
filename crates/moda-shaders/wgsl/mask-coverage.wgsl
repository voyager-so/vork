// #include "working-color.wgsl"
@group(0) @binding(1) var<storage, read> gradientWords: array<f32>;

fn gradientWord(word: u32) -> f32 {
  return gradientWords[word];
}

// #include "gradient-stops.wgsl"
// #include "gradient-geometry.wgsl"

        // One coverage draw of a mask (E7.18): the mask's placement and source, then the draw's paint. The
        // fragment resolves the paint's straight RGBA, turns it into coverage by the mask type (alpha: a;
        // luminance: luma(rgb) * a; a vector mask draws opaque white) and writes (coverage, 0, 0, a), which the
        // pipeline composites source-over, so a mask's fill and stroke layers stack as they draw.
        struct Globals {
          model: mat4x4<f32>,
          origin: vec2<f32>,
          invSize: vec2<f32>,
          source: u32,  // 0 = paint, 1 = text raster, 2 = image (sampled, times color)
          hasAncestorMask: u32,
          textOrigin: vec2<f32>,
          textInvSize: vec2<f32>,
          ancestorOrigin: vec2<f32>,
          ancestorInvSize: vec2<f32>,
          // Image-mode pattern placement (matches the visible pattern fill so the mask
          // silhouette lines up with the rendered image). Shape-local space.
          imagePatternOffset: vec2<f32>,
          imageTextureDims: vec2<f32>,
          imagePatternScale: vec2<f32>,
          imagePatternRotation: f32,
          luminance: u32,  // 1 = luminance mask
          // The draw's paint: a straight colour multiplier (a = layer x node opacity) and, for gradType > 0,
          // the path-gradient model (1 linear, 2 radial, 3 conic, 4 diamond; points in the 0-100 space of
          // gradBounds, node-local [x, y, w, h]).
          color: vec4<f32>,
          gradType: f32,
          gradRotation: f32,
          gradStart: vec2<f32>,
          gradEnd: vec2<f32>,
          stopRange: vec2<u32>,
          gradBounds: vec4<f32>,
          pictureFromAtlas: vec4f, // scale and offset from coverage texels to output pixels
          program: vec4<u32>, // material input offset, local clock, diagnostic site, stroke flag
        }
        @group(0) @binding(0) var<uniform> globals: Globals;
        @group(1) @binding(0) var textSampler: sampler;
        @group(1) @binding(1) var textTexture: texture_2d<f32>;
        @group(2) @binding(0) var ancestorSampler: sampler;
        @group(2) @binding(1) var ancestorMaskTexture: texture_2d<f32>;
        struct VSIn { @location(0) pos: vec2<f32> };
        struct VSOut {
          @builtin(position) position: vec4<f32>,
          @location(0) worldPos: vec2<f32>,
          @location(1) localPos: vec2<f32>,
        };
        @vertex fn vs_main(input: VSIn) -> VSOut { return maskVertex(input); }
        fn maskVertex(input: VSIn) -> VSOut {
          var out: VSOut;
          let world = globals.model * vec4<f32>(input.pos, 0.0, 1.0);
          out.worldPos = world.xy;
          out.localPos = input.pos;
          let uv = (world.xy - globals.origin) * globals.invSize;
          let clipX = uv.x * 2.0 - 1.0;
          let clipY = (1.0 - uv.y) * 2.0 - 1.0;
          out.position = vec4<f32>(clipX, clipY, 0.0, 1.0);
          return out;
        }

        // Extend the end stops and mix straight colours.
        fn gradientColor(t: f32) -> vec4<f32> {
          let base = globals.stopRange.x;
          let n = globals.stopRange.y;
          if (n == 0u) { return vec4<f32>(1.0); }
          if (n == 1u) { return gradientColorAt(base, 0u); }

          let first = gradientOffset(base, 0u);
          let last = gradientOffset(base, n - 1u);
          if (t <= first) { return gradientColorAt(base, 0u); }
          if (!(t < last)) { return gradientColorAt(base, n - 1u); }

          let interval = gradientInterval(base, n, t, first, last);
          let a = gradientColorAt(base, interval.upper - 1u);
          let b = gradientColorAt(base, interval.upper);
          let f = interval.fraction;
          return vec4<f32>(mix(a.rgb, b.rgb, f), gradientMixAlpha(a.a, b.a, f));
        }

        @fragment fn fs_main(input: VSOut) -> @location(0) vec4<f32> {
          var paint = globals.color;

          if (globals.source == 1u) {
            // Text: the raster (straight RGBA) at world-UV against its logical size.
            let uvText = (input.worldPos - globals.textOrigin) * globals.textInvSize;
            if (uvText.x < 0.0 || uvText.x > 1.0 || uvText.y < 0.0 || uvText.y > 1.0) { discard; }
            paint = paint * textureSample(textTexture, textSampler, uvText);
          } else if (globals.source == 2u || globals.source == 3u) {
            // Image mode: UVs are computed exactly like the visible pattern fill (WebGPUPathShaderFactory)
            // from the shape-local position, so the mask silhouette matches the rendered image under
            // offset / scale / rotation: offset in shape space, normalize by the texture dimensions, rotate,
            // then scale. No-repeat clips outside [0,1]. Fragments come from the tessellated fill geometry,
            // so the image is also clipped to the shape (and its corner radius).
            var uvImg = (input.localPos - globals.imagePatternOffset) / globals.imageTextureDims;
            let rot = globals.imagePatternRotation;
            if (abs(rot) > 0.001) {
              let cosr = cos(rot);
              let sinr = sin(rot);
              uvImg = vec2<f32>(uvImg.x * cosr - uvImg.y * sinr, uvImg.x * sinr + uvImg.y * cosr);
            }
            uvImg = uvImg / globals.imagePatternScale;
            // Sample unconditionally (textureSample needs uniform control flow), then clip
            // no-repeat by zeroing outside [0,1].
            var texel = textureSample(textTexture, textSampler, uvImg);
            if (globals.source == 3u && texel.a > 0.0) {
              // A rendered mask is the engine's own picture, in its working encoding: luminance is of sRGB.
              texel = vec4<f32>(workingToSrgb(texel.rgb / texel.a), texel.a);
            }
            let inBounds = uvImg.x >= 0.0 && uvImg.x <= 1.0 && uvImg.y >= 0.0 && uvImg.y <= 1.0;
            paint = paint * select(vec4<f32>(0.0), texel, inBounds);
          } else if (globals.gradType > 0.0) {
            let t = gradientBoxT(input.localPos - globals.gradBounds.xy, globals.gradBounds.zw,
              globals.gradType, globals.gradStart, globals.gradEnd, globals.gradRotation);
            paint = paint * gradientColor(t);
          }

          return maskCoverage(paint, maskAncestor(input.worldPos));
        }

        fn maskAncestor(world: vec2<f32>) -> f32 {
          // If we have an ancestor mask, sample and multiply by its coverage
          // This ensures nested containers properly compose their clip regions
          if (globals.hasAncestorMask == 1u) {
            let uvAncestor = (world - globals.ancestorOrigin) * globals.ancestorInvSize;
            // If outside ancestor bounds, discard (fully clipped)
            if (uvAncestor.x < 0.0 || uvAncestor.x > 1.0 || uvAncestor.y < 0.0 || uvAncestor.y > 1.0) {
              discard;
            }
            return textureSample(ancestorMaskTexture, ancestorSampler, uvAncestor).r;
          }

          return 1.0;
        }

        fn maskCoverage(paint: vec4<f32>, ancestor: f32) -> vec4<f32> {
          var coverage = paint.a;
          if (globals.luminance == 1u) {
            // CSS Masking's luminance coefficients, on the sRGB-encoded colour, times alpha.
            coverage = dot(clamp(paint.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.2125, 0.7154, 0.0721)) * paint.a;
          }

          coverage = coverage * ancestor;

          // Nothing to composite.
          if (paint.a < 0.001) { discard; }

          return vec4<f32>(coverage, 0.0, 0.0, paint.a);
        }
