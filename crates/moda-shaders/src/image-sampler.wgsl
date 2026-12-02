fn PREFIXPaintAddress(p: i32, size: i32, mode: u32) -> u32 {
    if mode == 1u { return u32(clamp(p, 0, size - 1)); }
    let period = select(size, size * 2, mode == 2u);
    // Floor modulus in unsigned magnitudes, including i32::MIN. A negative
    // address is one below the reflected nonnegative address ~p.
    let divisor = u32(period);
    let q = i32(select(u32(p) % divisor, divisor - 1u - (u32(~p) % divisor), p < 0));
    return u32(select(q, period - 1 - q, q >= size));
}

fn PREFIXPaintTexel(slot: u32, header: vec4u, p: vec2i) -> vec4f {
    let x = PREFIXPaintAddress(p.x, i32(header.y), header.w & 3u);
    let y = PREFIXPaintAddress(p.y, i32(header.z), (header.w >> 2u) & 3u);
    return textureLoad(TEXTURES[slot], vec2i(i32(x), i32(y)), i32(header.x));
}

// Normalize before scaling: a finite tiled coordinate need not fit in an i32
// texel address. Only the neighbouring filter taps need integer wrapping.
fn PREFIXPaintCoordinate(uv: f32, mode: u32) -> f32 {
    if mode == 1u { return clamp(uv, 0., 1.); }
    let period = select(1., 2., mode == 2u);
    // Keep the remainder on the original side of zero. Adding a period to
    // a tiny negative UV can round it onto the first texel of the next tile.
    let magnitude = abs(uv);
    return sign(uv) * (magnitude - floor(magnitude / period) * period);
}

fn PREFIXPaintLevel(slot: u32, header: vec4u, uv: vec2f, linear: bool) -> vec4f {
    let position = vec2f(PREFIXPaintCoordinate(uv.x, header.w & 3u),
                         PREFIXPaintCoordinate(uv.y, (header.w >> 2u) & 3u)) * vec2f(header.yz);
    if !linear { return PREFIXPaintTexel(slot, header, vec2i(floor(position))); }
    let p = position - 0.5;
    let q = vec2i(floor(p));
    let f = fract(p);
    return mix(mix(PREFIXPaintTexel(slot, header,q), PREFIXPaintTexel(slot, header,q+vec2i(1,0)),f.x),
               mix(PREFIXPaintTexel(slot, header,q+vec2i(0,1)), PREFIXPaintTexel(slot, header,q+vec2i(1,1)),f.x),f.y);
}

fn PREFIXNextPaintLevel(h: vec4u) -> vec4u {
    return vec4u(h.x + 1u, max(h.yz/2u, vec2u(1)), h.w);
}

fn PREFIXSample(slot: u32, header: vec4u, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    var h = header;
    let size = vec2f(h.yz);
    let footprint = max(length(dx*size), length(dy*size));
    if footprint <= 1. { return PREFIXPaintLevel(slot, h,uv,(h.w & 16u) != 0u); }
    let filterMode = h.w >> 5u;
    let linear = (filterMode & 1u) != 0u;
    if filterMode < 2u { return PREFIXPaintLevel(slot, h,uv,linear); }
    let blend = filterMode >= 4u;
    let lod = min(log2(footprint), f32(firstLeadingBit(max(h.y, h.z))));
    let base = u32(select(floor(lod + 0.5), floor(lod), blend));
    for (var level = 0u; level < base; level++) { h = PREFIXNextPaintLevel(h); }
    let value = PREFIXPaintLevel(slot, h, uv, linear);
    if !blend || max(h.y,h.z)==1u { return value; }
    return mix(value, PREFIXPaintLevel(slot, PREFIXNextPaintLevel(h),uv,linear), fract(lod));
}
