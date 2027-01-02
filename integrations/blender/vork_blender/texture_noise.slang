// SPDX-License-Identifier: GPL-3.0-or-later
// Bob Jenkins' public-domain lookup3 finalizer, for three integer coordinates.
uint latticeStep(uint a, uint b, uint shift) {
    return (a ^ b) - ((b << shift) | (b >> (32u - shift)));
}
uint finalizeLattice(uint3 seed) {
    uint z = latticeStep(seed.z, seed.y, 14u);
    uint x = latticeStep(seed.x, z, 11u);
    uint y = latticeStep(seed.y, x, 25u);
    z = latticeStep(z, y, 16u);
    x = latticeStep(x, z, 4u);
    y = latticeStep(y, x, 14u);
    return latticeStep(z, y, 24u);
}

// Improved Perlin noise. Each lattice vertex contributes the projection
// onto one of the edge directions, weighted by a separable quintic kernel.
float gradientField(float3 p) {
    int3 base = int3(floor(p));
    float3 f = frac(p);
    float3 fade = f*f*f*(10. + f*(6.*f - 15.));
    float sum = 0.;
    for (int i = 0; i < 8; ++i) {
        int3 corner = int3(i & 1, (i >> 1) & 1, i >> 2);
        uint g = finalizeLattice(uint3(base + corner) + 0xdeadbf08u) & 15u;
        float3 d = f - float3(corner);
        float u = g < 8u ? d.x : d.y;
        float v = g < 4u ? d.y : ((g == 12u || g == 14u) ? d.x : d.z);
        float3 w = lerp(1. - fade, fade, float3(corner));
        sum += w.x*w.y*w.z * (((g & 1u) == 0u ? u : -u) + ((g & 2u) == 0u ? v : -v));
    }
    return .982 * sum;
}

// Bob Jenkins' public-domain lookup3 mix for the four-coordinate case.
uint3 latticeRound(uint3 v, uint shift) {
    uint rotated = (v.z << shift) | (v.z >> (32u - shift));
    return uint3(v.y, v.z + v.y, (v.x - v.z) ^ rotated);
}
uint latticeKey(uint4 cell, int dims) {
    uint3 v = cell.xyz + (0xdeadbefcu + 4u * uint(dims));
    if (dims == 4) {
        v = latticeRound(latticeRound(latticeRound(v, 4u), 6u), 8u);
        v = latticeRound(latticeRound(latticeRound(v, 16u), 19u), 4u);
        v.x += cell.w;
    }
    return finalizeLattice(v);
}

// White Noise keys the IEEE coordinates directly. The other two
// channels append an axis, or permute the four occupied axes in 4D.
float3 whiteField(float3 p, float w, int dims) {
    float4 key = dims == 1 ? float4(w,0.,0.,0.) :
                 dims == 2 ? float4(p.xy,0.,0.) : float4(p,w);
    float4 green = key.zxwy, blue = key.wzyx;
    if (dims < 4) {
        green = blue = key;
        green[dims] = 1.;
        blue[dims] = 2.;
    }
    int extra = min(dims+1,4);
    return float3(latticeKey(asuint(key),dims),
                  latticeKey(asuint(green),extra),
                  latticeKey(asuint(blue),extra)) / 4294967295.;
}

// Improved Perlin gradients. Scale factors measured against unit octave
// samples in Cycles, independently for each dimensionality.
float gradientND(float4 p, int dims) {
    if (dims == 3) return gradientField(p.xyz);
    int4 base = int4(floor(p));
    float4 f = frac(p);
    float4 fade = f*f*f*(10. + f*(6.*f - 15.));
    float sum = 0.;
    [loop] for (int i = 0; i < (1 << dims); ++i) {
        int4 corner = int4(i&1, (i>>1)&1, (i>>2)&1, i>>3);
        uint g = latticeKey(uint4(base+corner), dims) & 31u;
        float4 d = f - float4(corner);
        float4 w = lerp(1. - fade, fade, float4(corner));
        if (dims == 1) {
            float slope = float(1u + (g & 7u));
            sum += w.x*d.x*((g & 8u) == 0u ? slope : -slope);
        } else if (dims == 2) {
            float2 v = (g & 4u) == 0u ? d.xy : d.yx;
            sum += w.x*w.y*(((g&1u)==0u ? v.x : -v.x) + ((g&2u)==0u ? 2.*v.y : -2.*v.y));
        } else {
            float a = g < 24u ? d.x : d.y;
            float b = g < 16u ? d.y : d.z;
            float c = g < 8u ? d.z : d.w;
            sum += w.x*w.y*w.z*w.w * (((g&1u)==0u ? a : -a) +
                ((g&2u)==0u ? b : -b) + ((g&4u)==0u ? c : -c));
        }
    }
    return sum * (dims == 1 ? .25 : dims == 2 ? .6616 : .8344);
}

float fractalND(float4 p, NoiseOptions opt) {
    int mode = int(opt.type);
    float detail = clamp(opt.detail, 0., 15.);
    float sum = mode == int(NoiseType.Multifractal) ? 1. : 0.;
    float weight = 1., amplitude = 1., mass = 0.;
    [loop] for (int i = 0; i <= int(ceil(detail)); ++i) {
        float portion = i > int(detail) ? frac(detail) : 1.;
        float n = gradientND(p, opt.dimensions);
        if (mode == int(NoiseType.FBM)) {
            float next = sum + amplitude*n;
            if (portion < 1. && opt.normalize)
                return .5 + .5*lerp(sum/mass, next/(mass+amplitude), portion);
            sum += portion*amplitude*n;
            mass += amplitude;
        } else if (mode == int(NoiseType.Multifractal)) {
            sum *= 1. + portion*amplitude*n;
        } else if (mode == int(NoiseType.Hetero_Terrain)) {
            sum += portion*amplitude*(n+opt.offset)*(i == 0 ? 1. : sum);
        } else if (mode == int(NoiseType.Hybrid_Multifractal)) {
            if (weight <= .001) break;
            float contribution = min(weight, 1.)*amplitude*(n+opt.offset);
            sum += portion*contribution;
            weight = opt.gain*contribution;
        } else {
            if (portion < 1.) break;
            float ridge = opt.offset - abs(n);
            float signal = weight*ridge*ridge;
            sum += amplitude*signal;
            weight = saturate(signal*opt.gain);
        }
        amplitude *= max(0., opt.roughness);
        p *= opt.lacunarity;
    }
    return mode == int(NoiseType.FBM) && opt.normalize ? .5 + .5*sum/mass : sum;
}

float4 noiseOffsetND(int dims, int seed) {
    float4 v = 0.;
    for (int i = 0; i < dims; ++i) {
        uint4 key = uint4(asuint(float(seed)), asuint(float(i)), 0u, 0u);
        v[i] = 100. + 100.*(float(latticeKey(key, dims == 1 ? 1 : 2))/4294967295.);
    }
    return v;
}
float4 pointND(float3 vector, NoiseOptions opt) {
    int dims = opt.dimensions;
    float4 p = dims == 1 ? float4(opt.w,0.,0.,0.) :
               dims == 2 ? float4(vector.xy,0.,0.) : float4(vector,dims == 4 ? opt.w : 0.);
    p *= opt.scale;
    if (opt.distortion == 0.) return p;
    float4 result = p;
    [loop] for (int i = 0; i < dims; ++i)
        result[i] += opt.distortion*gradientND(p+noiseOffsetND(dims,i), dims);
    return result;
}
float textureNoise(float3 vector, NoiseOptions opt) {
    return fractalND(pointND(vector,opt),opt);
}
float3 textureNoiseColor(float3 vector, NoiseOptions opt) {
    float4 p = pointND(vector,opt);
    int d = opt.dimensions;
    float3 result;
    [loop] for (int channel = 0; channel < 3; ++channel) {
        float4 point = channel == 0 ? p : p + noiseOffsetND(d, d + channel - 1);
        result[channel] = fractalND(point, opt);
    }
    return result;
}

// Wave's coordinate bias prevents samples on an integer cell boundary
// from flipping sides as the point is transformed.
float textureWave(float3 point, WaveOptions opt) {
    float3 p = (point * opt.scale + 1e-6) * .999999;
    if (opt.distortion != 0.) {
        NoiseOptions fractal = NoiseOptions();
        fractal.scale = opt.detail_scale;
        fractal.detail = opt.detail;
        fractal.roughness = opt.detail_roughness;
        fractal.normalize = true;
        opt.phase_offset += opt.distortion * (2. * fractalND(float4(p * fractal.scale,0.), fractal) - 1.);
        opt.distortion = 0.;
    }
    if (int(opt.type) == int(WaveType.Bands) && int(opt.direction) == int(WaveDirection.Diagonal))
        p *= .5;
    opt.scale = 1.;
    return wave(p, opt);
}
