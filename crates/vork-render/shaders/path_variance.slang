import path_moment;
[[vk::binding(0,0)]] RWStructuredBuffer<PathMoment> moments : register(u0);
[[vk::binding(1,0)]] ConstantBuffer<uint4> config : register(b1);
groupshared float partial[256], rms[32], hinges[4];

static const uint strata_per_phase = 16u;
static const uint lanes_per_phase = 128u;

// Run once per exposure. Each checkerboard supplies the entire stopping
// budget for the other checkerboard, including its frame-wide scale.
[shader("compute")][numthreads(256,1,1)]
void reduce(uint lane : SV_GroupIndex) {
    let width = config.x;
    let height = config.y;
    let pixels = width * height;
    let phase = lane / lanes_per_phase;
    let local = lane % lanes_per_phase;
    let phase_pixels = (pixels + 1u - phase) / 2u;
    let blocks = phase_pixels / lanes_per_phase;
    let tail = phase_pixels % lanes_per_phase;
    float sum = 0.;
    for (uint block = 0u; block < blocks + uint(tail != 0u); block++) {
        // Rotate the strata across blocks. Each row-major pixel pair contains
        // one pixel of each phase, including pairs that span an odd-width row.
        let pair = block * lanes_per_phase + (local ^ (block & 15u));
        if (pair >= phase_pixels) break;
        let first = pair * 2u;
        let first_phase = (first % width + first / width) & 1u;
        let pixel = first + (first_phase ^ phase);
        sum += path_rgb_m2(moments[pixel]) / float(phase_pixels);
    }
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = lanes_per_phase / 2u; step >= strata_per_phase; step >>= 1u) {
        if (local < step) partial[lane] += partial[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }

    // Winsorize stratum means at the outer Tukey fence in RMS noise.
    let strata = min(strata_per_phase, phase_pixels);
    let count = (lanes_per_phase / strata_per_phase) * blocks + tail / strata_per_phase
        + uint((local ^ (blocks & 15u)) < tail % strata_per_phase);
    let stratum = phase * strata_per_phase + local;
    if (local < strata) rms[stratum] = sqrt(partial[lane] / float(count));
    GroupMemoryBarrierWithGroupSync();
    if (local < strata) {
        uint rank = 0u;
        for (uint j = 0u; j < strata; j++) {
            let peer = rms[phase * strata_per_phase + j];
            rank += uint(peer < rms[stratum] || (peer == rms[stratum] && j < local));
        }
        if (rank == (strata - 1u) / 4u) hinges[phase * 2u] = rms[stratum];
        if (rank == 3u * (strata - 1u) / 4u) hinges[phase * 2u + 1u] = rms[stratum];
    }
    GroupMemoryBarrierWithGroupSync();
    if (local < strata) {
        let high = hinges[phase * 2u + 1u];
        let fence = high + 3. * (high - hinges[phase * 2u]);
        if (rms[stratum] > fence) partial[lane] = fence * fence * float(count);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint step = strata_per_phase / 2u; step > 0u; step >>= 1u) {
        if (local < step) partial[lane] += partial[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) moments[pixels].variance.xy = float2(partial[0], partial[lanes_per_phase]);

    let columns = (width + 7u) / 8u;
    let tiles = columns * ((height + 7u) / 8u);
    for (uint tile = lane; tile < tiles; tile += 256u) {
        let origin = uint2(tile % columns, tile / columns) * 8u;
        let extent = min(uint2(8u), uint2(width, height) - origin);
        float2 rgb = 0.;
        float2 coverage = 0.;
        uint2 counts = 0u;
        for (uint y = 0u; y < extent.y; y++) {
            for (uint x = 0u; x < extent.x; x++) {
                let checker = (x + y) & 1u;
                let pilot = moments[(origin.y + y) * width + origin.x + x];
                rgb[checker] += path_rgb_m2(pilot);
                let alpha = max(abs(pilot.mean.w), .01);
                coverage[checker] = max(coverage[checker], pilot.variance.w / (alpha * alpha));
                counts[checker]++;
            }
        }
        // A one-pixel tile has no independent local pilot. Its pixel uses the full cap.
        moments[pixels + 1u + tile].variance = float4(rgb / float2(max(counts, uint2(1u))),
            select(counts > 0u, coverage, float2(asfloat(0x7f800000u))));
    }
}
