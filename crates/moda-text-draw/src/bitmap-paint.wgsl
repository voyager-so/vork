fn emojiPaint(input: VSOut) -> vec4f {
    let local = mix(emoji.rect.xy, emoji.rect.zw, input.uv);
    return samplePicturePaint(input.pos.xy, frameUniforms.pictureFromRaster, vec4f(local,0,0), PicturePaintContext(emoji.size, emoji.ink, emoji.indices, emoji.run, emoji.clock, emoji.inputs));
}
@fragment fn checkCoverage(input: VSOut) -> @location(0) vec4f {
    let value = emojiPaint(input);
    if textureSample(texImg, samp, input.uv).a <= 0. { discard; }
    return checkedPathPaint(value, emoji.site, emoji.mode == 1u, emoji.inputs);
}
@fragment fn fsPaint(input: VSOut) -> GLYPH_OUTPUT {
    let paint = emojiPaint(input);
    let bitmap = textureSample(texImg, samp, input.uv);
    if bitmap.a == 0. { discard; }
    if outsideRectClip(input.pos.xy, input.clip) { discard; }
    if emoji.mode == 0u {
        let alpha = bitmap.a*params.y*paint.a;
        return bitmapOutput(vec4f(bitmap.rgb,alpha),vec3f(0),alpha,1.);
    }
    return glyphOutput(paint,bitmap.a*params.y);
}
