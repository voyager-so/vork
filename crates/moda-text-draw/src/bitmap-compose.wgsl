// Each tile lists the Swash glyph images that touch its filter footprint, in
// painter order. A brush is evaluated with the same context as the vector draw.
@group(1) @binding(2) var<storage,read> spans: array<u32>;
@group(1) @binding(4) var<storage,read> displayPalette: array<u32>;
@group(0) @binding(5) var<storage,read_write> publishPalette: array<atomic<u32>>;

// working-color begin
fn workingRgb(c: vec3<f32>) -> vec3<f32> { return c; }
fn workingToSrgb(c: vec3<f32>) -> vec3<f32> { return c; }
// working-color end

fn finiteBrush(color: vec4f) -> bool {
    return all((bitcast<vec4u>(color) & vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}
fn spanAt(slot: u32) -> u32 { return 7u+18u*slot; }
fn spanAlpha(at: u32) -> f32 { return bitcast<f32>(spans[at+15] & 0x7fffffffu); }
fn paletteAt(slot: u32) -> u32 { return 1u+4u*slot; }


fn bitmapTile(q: vec2i, dims: vec2i) -> vec2u {
    let tile = vec2u(clamp(q,vec2i(0),dims-1))/32u;
    let pair = spans[3] + 2u*(tile.y*spans[1]+tile.x);
    return vec2u(spans[pair],spans[pair+1u]);
}
fn spanSample(at: u32, q: vec2i, dims: vec2i) -> vec4f {
    let corner = vec2i(i32(spans[at+12]),i32(spans[at+13]));
    let size = vec2i(i32(spans[at+14]&65535u),i32(spans[at+14]>>16u));
    let offset = q-corner;
    if any(q<vec2i(0)) || any(q>=dims) || any(offset<vec2i(0)) || any(offset>=size) { return vec4f(0); }
    return unpack4x8unorm(spans[spans[at+11]+u32(offset.y*size.x+offset.x)]);
}

fn applyTexel(dst: vec4f, at: u32, local: vec2f, step: vec2f, sample: vec4f, brush: vec4f) -> vec4f {
    let intrinsic = (spans[at+15]>>31u)!=0u;
    let material = spans[at+8]!=0xffffffffu && !intrinsic;
    var rgb = workingRgb(sample.rgb);
    var opacity = spanAlpha(at)*brush.a;
    let fixed = spans[at+17u];
    if fixed!=0u {
        let color = fixedBrush(fixed,local,vec2f(step.x,0),vec2f(0,step.y));
        if !intrinsic { rgb=color.rgb; }
        opacity *= color.a;
    }
    let associated = select(rgb*opacity,brush.rgb*spanAlpha(at),material);
    let source = vec4f(associated,opacity)*sample.a;
    return source + dst*(1.-source.a);
}

@vertex fn vsBitmap(@builtin(vertex_index) vertex:u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vertex<<1u)&2u),f32(vertex&2u));
    return vec4f(uv*2.-1.,0.,1.);
}

// The source-grid pass records coverage errors alongside the cached picture.
// Cull its receipt triangle at the vertex for a finite bitmap. A failed bitmap
// reports even when its display quad is offscreen, occluded, or clipped.
@vertex fn vsCheckBitmap(@builtin(vertex_index) vertex:u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vertex<<1u)&2u),f32(vertex&2u));
    return vec4f(select(vec2f(-1.),uv*2.-1.,displayPalette[0]!=0u),0.,1.);
}
@fragment fn checkCoverage() -> @location(0) vec4f {
    reportBitmapError(displayPalette[0]-1u);
    return vec4f(0);
}

// Uniform programs have one evaluation per distinct context.
@fragment fn fsPalette() -> @location(0) vec4f {
    for (var slot=0u; slot<spans[2]; slot++) {
        let at = spanAt(spans[spans[4]+slot]);
        let bits = bitcast<vec4u>(rawBrush(at,vec2f(0)));
        let base = paletteAt(slot);
        for (var c=0u; c<4u; c++) { atomicStore(&publishPalette[base+c],bits[c]); }
    }
    return vec4f(0);
}

// Hardware quads are aligned to source texels. Every lane in a tile visits
// the same spans, including uncovered lanes needed by neighbouring derivatives.
fn composeBitmap(pixel:vec4f) -> vec4f {
    let dims = vec2i(i32(spans[5]),i32(spans[6]));
    let q = vec2i(pixel.xy);
    // Use the affine source-grid step directly. Normalizing every position
    // first perturbs the difference between adjacent lanes of an affine brush.
    let step = (emoji.rect.zw-emoji.rect.xy)/vec2f(dims);
    let local = emoji.rect.xy + pixel.xy*step;
    let tile = bitmapTile(q,dims);
    var color = vec4f(0);
    for (var i=0u; i<tile.y; i++) {
        let at = spanAt(spans[tile.x+i]);
        let corner=vec2i(i32(spans[at+12]),i32(spans[at+13]));
        let size=vec2i(i32(spans[at+14]&65535u),i32(spans[at+14]>>16u));
        let quad=q & vec2i(-2);
        if any(corner>=quad+2) || any(corner+size<=quad) { continue; }
        var brush:vec4f;
        if emoji.mode==3u {
            let base = paletteAt(spans[at+16]);
            brush=bitcast<vec4f>(vec4u(atomicLoad(&publishPalette[base]),atomicLoad(&publishPalette[base+1]),
                                      atomicLoad(&publishPalette[base+2]),atomicLoad(&publishPalette[base+3])));
        } else { brush=rawBrush(at,local); }
        let sample=spanSample(at,q,dims);
        if sample.a>0. {
            if !finiteBrush(brush) {
                let inputs=spans[at+9];
                atomicMax(&publishPalette[0],inputs+1u);
            } else { color=applyTexel(color,at,local,step,sample,brush); }
        }
    }
    return color;
}

fn nativeTexel(color: vec4f) -> vec4f {
    // CPU bitmap uploads round each converted component to binary16 before
    // filtering. Match that conversion explicitly at the attachment boundary.
    let bits = bitcast<vec4u>(color);
    let rounded = (bits + vec4u(4095u) + ((bits >> vec4u(13u)) & vec4u(1u))) & vec4u(0xffffe000u);
    return select(bitcast<vec4f>(rounded),round(color*16777216.)/16777216.,abs(color)<vec4f(1./16384.));
}


@fragment fn fsBitmap(@builtin(position) pixel:vec4f) -> @location(0) vec4f {
    return nativeTexel(composeBitmap(pixel));
}
