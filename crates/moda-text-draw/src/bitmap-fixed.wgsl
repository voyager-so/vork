fn gradientWord(word: u32) -> f32 {
    return bitcast<f32>(spans[word]);
}

// Fixed brushes are sampled at the source texel centres. Their colour and
// opacity participate in the same ordered source-over as every other span.
fn brushFloat2(at: u32) -> vec2f {
    return bitcast<vec2f>(vec2u(spans[at], spans[at+1u]));
}
fn fixedBrush(at: u32, local: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    let kind = spans[at];
    if kind == 0u {
        if spans[at+9u] == 0xffffffffu { return vec4f(0); }
        let extent = brushFloat2(at+6u);
        let uv = (local - brushFloat2(at+4u)) / extent;
        if spans[at+3u] == 0u && (any(uv < vec2f(0)) || any(uv > vec2f(1))) { return vec4f(0); }
        let header = vec4u(0u, spans[at+1u], spans[at+2u], spans[at+8u]);
        let color = fixedImageSample(spans[at+9u], header, uv, dx/extent, dy/extent);
        if color.a <= 0. { return vec4f(0); }
        return vec4f(color.rgb/color.a,color.a);
    }
    let size = max(emoji.size,vec2f(1));
    let flags = bitcast<f32>(spans[at+3u]);
    let color = applyGradient(local-size*0.5,size*0.5,size.x,size.y,f32(kind),
        brushFloat2(at+4u),brushFloat2(at+6u),bitcast<f32>(spans[at+2u]),vec2u(at+8u,spans[at+1u]),flags);
    return vec4f(workingRgb(color.rgb),color.a);
}
