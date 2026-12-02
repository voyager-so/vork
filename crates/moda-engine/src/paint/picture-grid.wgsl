// Broadcast one lane's RGBA across its quad with core fragment operations.
// The absolute difference between a nonnegative value and zero is that value.
// Two exact 16-bit halves preserve every f32 bit, including nonfinite results.
fn quadSelectedHalf(halfWord: vec4u, selected: bool) -> vec4u {
    let source = select(vec4f(0), vec4f(halfWord), selected);
    return vec4u(abs(dpdyFine(abs(dpdxFine(source)))));
}
fn quadSelectedPaint(value: vec4f, selected: bool) -> vec4f {
    let bits = bitcast<vec4u>(value);
    let low = quadSelectedHalf(bits & vec4u(65535u), selected);
    let high = quadSelectedHalf(bits >> vec4u(16u), selected);
    return bitcast<vec4f>(low | (high << vec4u(16u)));
}

// A capture can be denser, coarser or offset from the picture. Each hardware
// lane evaluates the picture quad containing one capture sample in turn.
fn samplePicturePaint(pixelPosition: vec2f, mapping: vec4f, coords: vec4f, ctx: PicturePaintContext) -> vec4f {
    if !pathPaintUsesDerivatives || all(mapping == vec4f(1,1,0,0)) {
        return evaluatePicturePaint(coords, ctx);
    }
    let gain = mapping.xy;
    let offset = mapping.zw;
    let atlas = floor(pixelPosition) + 0.5;
    let quad = floor(atlas * 0.5) * 2.0 + 0.5;
    let lane = vec2u(atlas - quad);
    let picture = fma(atlas, gain, offset);
    let dx = dpdxFine(coords);
    let dy = dpdyFine(coords);
    var result = vec4f(0);
    for (var i = 0u; i < 4u; i++) {
        let anchor = vec2u(i & 1u, i >> 1u);
        let pixel = vec2i(floor(fma(quad + vec2f(anchor), gain, offset)));
        let parity = vec2u(pixel & vec2i(1));
        let pictureSample = vec2f(pixel - vec2i(parity)) + vec2f(lane) + 0.5;
        let shift = (pictureSample - picture) / gain;
        let at = fma(dy, vec4f(shift.y), fma(dx, vec4f(shift.x), coords));
        let value = evaluatePicturePaint(at, ctx);
        let anchorValue = quadSelectedPaint(value, all(lane == parity));
        if all(lane == anchor) { result = anchorValue; }
    }
    return result;
}
