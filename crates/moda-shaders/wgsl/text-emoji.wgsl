
struct VSOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) clip: vec4f };
// #include "frame-uniform.wgsl"
// #include "text-output.wgsl"
// #include "rect-clip.wgsl"
@group(0) @binding(1) var<uniform> model: mat4x4<f32>;
struct EmojiPaint { ink: vec4f, indices: vec4u, rect: vec4f, size: vec2f, run: u32, inputs: u32, clock: u32, site: u32, mode: u32 }
@group(0) @binding(2) var<uniform> emoji: EmojiPaint;
@group(0) @binding(3) var<uniform> params: vec4f; // x=zDepth, y=nodeOpacity
@group(0) @binding(4) var<uniform> pageClip: vec4f; // x, y, w, h in world space
@group(1) @binding(0) var samp: sampler;
@group(1) @binding(1) var texImg: texture_2d<f32>;

@vertex fn vs(@location(0) pos: vec2f, @location(1) uv: vec2f) -> VSOut {
  var o: VSOut;
  let world = model * vec4f(pos, 0.0, 1.0);
  o.pos = frameUniforms.viewProjection * world;
  o.pos.z = params.x;
  o.uv = uv;
  o.clip = projectRectClip(pageClip);
  return o;
}

@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  if (outsideRectClip(in.pos.xy, in.clip)) {
    discard;
  }
  let rgba = textureSample(texImg, samp, in.uv);
  // Apply node opacity to alpha only (match MSDF semantics)
  let finalAlpha = rgba.a * params.y;
  return nativeTextOutput(rgba.rgb, finalAlpha);
}

// Native and program-painted text publish the same associated bitmap.
@fragment fn fsRaster(input: VSOut) -> @location(0) vec4f {
  if outsideRectClip(input.pos.xy,input.clip) { discard; }
  return textureSampleLevel(texImg,samp,input.uv,0.)*params.y;
}
