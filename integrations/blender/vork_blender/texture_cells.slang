// SPDX-License-Identifier: GPL-3.0-or-later
// PCG3D (Jarzynski and Olano, JCGT 2020). The signed shift and 31-bit
// range follow the convention described in Cycles util/hash.h (Apache-2.0).
float3 cellJitter(int3 cell) {
    uint3 state = uint3(cell) * 1664525u + 1013904223u;
    for (int roundIndex = 0; roundIndex < 2; ++roundIndex) {
        for (int axis = 0; axis < 3; ++axis) {
            state.x += state.y * state.z;
            state = state.yzx;
        }
        if (roundIndex == 0) state ^= uint3(int3(state) >> 16);
    }
    return float3(state & 0x7fffffffu) / 2147483647.;
}

VoronoiResult nearestCell(float3 point, VoronoiOptions opt) {
    float3 p = point * opt.scale;
    int3 cell = int3(floor(p));
    float3 local = frac(p);
    float jitter = saturate(opt.randomness);
    bool second = int(opt.feature) == int(VoronoiFeature.F2);
    float best = 1e20;
    float runnerUp = 1e20;
    float3 firstSite = 0., firstColor = 0.;
    VoronoiResult result = {};
    for (int i = 0; i < 27; ++i) {
        int3 offset = int3(i%3, (i/3)%3, i/9) - 1;
        float3 color = cellJitter(cell + offset);
        float3 site = float3(offset) + jitter * color;
        float3 delta = site - local;
        float d2 = dot(delta, delta);
        if (d2 < best) {
            runnerUp = best;
            result.position = firstSite;
            result.color = firstColor;
            best = d2;
            firstSite = site;
            firstColor = color;
        } else if (d2 < runnerUp) {
            runnerUp = d2;
            result.position = site;
            result.color = color;
        }
    }
    result.distance = sqrt(second ? runnerUp : best);
    result.position = float3(cell) + (second ? result.position : firstSite);
    if (!second) result.color = firstColor;
    if (opt.normalize) result.distance /= sqrt(3.) * (.5 + .5*jitter) * (second ? 2. : 1.);
    result.position = opt.scale == 0. ? float3(0.) : result.position / opt.scale;
    return result;
}
