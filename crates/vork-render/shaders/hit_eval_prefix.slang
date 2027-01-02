// Secondary hit wavefront binning: resets counters, computes per-material
// prefix sums and indirect dispatch arguments (separate from hit_eval_args in
// Group 4 to avoid wgpu STORAGE_READ_WRITE + INDIRECT conflicts).
[[vk::binding(0,0)]] ConstantBuffer<uint4> hit_eval_config : register(b0);
[[vk::binding(1,0)]] RWStructuredBuffer<uint> hit_eval_bins : register(u1);
[[vk::binding(2,0)]] RWStructuredBuffer<uint> hit_eval_args : register(u2);

[shader("compute")]
[numthreads(64,1,1)]
void reset(uint3 gid : SV_DispatchThreadID) {
    let bins = hit_eval_config.z;
    if (gid.x == 0u) {
        hit_eval_bins[0u] = 0u;
        hit_eval_bins[1u] = 0u;
        hit_eval_bins[2u] = 0u;
    }
    let passes = (bins + 63u) / 64u;
    for (uint p = 0u; p < passes; p++) {
        let b = p * 64u + gid.x;
        if (b < bins) {
            hit_eval_bins[3u + b] = 0u;
        }
    }
}

[shader("compute")]
[numthreads(64,1,1)]
void prefix(uint3 gid : SV_DispatchThreadID) {
    if (gid.x != 0u) { return; }
    let bins = hit_eval_config.z;
    // After scatter the last bin is free. Publish its child list without
    // touching the parents, their material offsets or the continuation count.
    if (hit_eval_config.x == ~0u) {
        let b = bins - 1u;
        let count = hit_eval_bins[3u + b];
        hit_eval_bins[3u + b] = 0u;
        hit_eval_bins[3u + bins + b] = count;
        let arg = 8u + 4u * b;
        hit_eval_args[arg] = (count + 63u) / 64u;
        hit_eval_args[arg + 1u] = 1u;
        hit_eval_args[arg + 2u] = 1u;
        hit_eval_args[arg + 3u] = count;
        // The continuation dispatch has finished consuming its arguments.
        // Report both queues together. Only prepare_continue may reset the
        // parent bins, and only after the last visibility reply.
        hit_eval_args[7u] = uint(count != 0u) | (uint(hit_eval_bins[1u] != 0u) << 1u);
        return;
    }
    var running = 0u;
    for (uint b = 0u; b < bins; b++) {
        let count = hit_eval_bins[3u + b];
        hit_eval_bins[3u + bins + b] = running;
        hit_eval_bins[3u + 2u * bins + b] = running;
        let arg = 8u + 4u * b;
        hit_eval_args[arg] = (count + 63u) / 64u;
        hit_eval_args[arg + 1u] = 1u;
        hit_eval_args[arg + 2u] = 1u;
        hit_eval_args[arg + 3u] = count;
        running += count;
    }
    hit_eval_bins[0u] = running;
    hit_eval_args[0u] = (running + 63u) / 64u;
    hit_eval_args[1u] = 1u;
    hit_eval_args[2u] = 1u;
    hit_eval_args[3u] = running;
}

[shader("compute")]
[numthreads(64,1,1)]
void prepare_continue(uint3 gid : SV_DispatchThreadID) {
    let bins = hit_eval_config.z;
    if (gid.x == 0u) {
        let count = min(hit_eval_bins[1u], hit_eval_config.y);
        hit_eval_bins[2u] = count;
        hit_eval_args[4u] = (count + 63u) / 64u;
        hit_eval_args[5u] = 1u;
        hit_eval_args[6u] = 1u;
        hit_eval_args[7u] = count;
        hit_eval_bins[0u] = 0u;
        hit_eval_bins[1u] = 0u;
    }
    let passes = (bins + 63u) / 64u;
    for (uint p = 0u; p < passes; p++) {
        let b = p * 64u + gid.x;
        if (b < bins) {
            hit_eval_bins[3u + b] = 0u;
        }
    }
}
