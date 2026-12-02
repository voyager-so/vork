fn spanContext(at: u32) -> PicturePaintContext {
    let ink = bitcast<vec4f>(vec4u(spans[at],spans[at+1],spans[at+2],spans[at+3]));
    let ids = vec4u(spans[at+4],spans[at+5],spans[at+6],spans[at+7]);
    return PicturePaintContext(emoji.size,ink,ids,spans[at+10],emoji.clock,spans[at+9]);
}

// Return the four authored components unmodified. Coverage decides whether
// an invalid return belongs to the shape.
fn rawBrush(at: u32, local: vec2f) -> vec4f {
    bitmapPaintUnit = spans[at+8];
    if bitmapPaintUnit == 0xffffffffu { return vec4f(0,0,0,1); }
    return evaluatePicturePaint(vec4f(local,0,0),spanContext(at));
}
fn reportBitmapError(inputs:u32) {
    _ = checkedPathPaint(vec4f(bitcast<f32>(0x7fc00000u)),emoji.site,false,inputs);
}
