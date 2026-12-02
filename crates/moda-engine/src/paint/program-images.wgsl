@group(3) @binding(2) var<storage,read> paintSamplers: array<u32>;
@group(3) @binding(3) var paintTextures: binding_array<texture_2d<f32>, IMAGE_COUNT>;

fn vork_sample_image(slot: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    if slot == 0xffffffffu { return vec4f(1); }
    let size = textureDimensions(paintTextures[slot], 0);
    return materialImageSample(slot, vec4u(0u,size,paintSamplers[slot]),uv,dx,dy);
}
