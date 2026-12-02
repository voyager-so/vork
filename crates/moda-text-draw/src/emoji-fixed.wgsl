@group(2) @binding(2) var<storage,read> spans:array<u32>;
// Only the fixed brush alpha is used. RGB comes from the ordinary intrinsic texture.
fn workingRgb(c:vec3f) -> vec3f { return c; }
@fragment fn fsPaint(input: VSOut) -> GLYPH_OUTPUT {
    let local = mix(emoji.rect.xy,emoji.rect.zw,input.uv);
    let brush = fixedBrush(0u,local,dpdx(local),dpdy(local));
    let bitmap = textureSample(texImg,samp,input.uv);
    if outsideRectClip(input.pos.xy,input.clip) || brush.a<=0. { discard; }
    let alpha = bitmap.a*params.y*brush.a;
    return bitmapOutput(vec4f(bitmap.rgb,alpha),vec3f(0),alpha,1.);
}
