import sim;

public struct Inputs {
    public float3 box_center;
    public float3 box_size;
    public float min_flame;
    public float min_temp;
    public float2 size_range;
    public float2 temp_range;
    public float lift;
    public float jitter;
    public float emission_scale;
};

float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0x00ffffffu) / 16777216.0;
}

public ParticleBirth source(Point p, Inputs i) {
    float3 u = float3(hash01(5u * p.id), hash01(5u * p.id + 1u), hash01(5u * p.id + 2u));
    float3 pos = i.box_center + (u - 0.5) * i.box_size;

    FieldStencil s = field_stencil(pos, domain_load(0), domain_load(1), shape_load(0));
    float flame = 0.0;
    float temp = 0.0;
    float3 wind = 0.0;
    for (uint k = 0u; k < 8u; ++k) {
        int3 c = s.cell(k);
        if (!s.contains(c)) continue;
        uint row = pages_load(s.tile(c));
        if (row == 0xffffffffu) continue;
        uint idx = s.index(c, row);
        float w = s.weight(k);
        flame += w * flame_load(idx);
        temp += w * temperature_load(idx);
        wind += w * flow_load(idx);
    }

    ParticleBirth b = {};
    bool hot = (i.min_flame > 0.0 && flame >= i.min_flame)
            || (i.min_temp > 0.0 && temp >= i.min_temp);
    b.active = hot;
    b.position = pos;

    float3 j = float3(
        hash01(5u * p.id + 3u) * 2.0 - 1.0,
        hash01(5u * p.id + 4u),
        hash01(7u * p.id + 11u) * 2.0 - 1.0
    );
    b.velocity = wind + float3(0.0, i.lift, 0.0) + j * i.jitter;

    float s_rand = hash01(p.id ^ 0x9e3779b9u);
    float t_rand = hash01(p.id ^ 0x85ebca6bu);
    float heat_boost = saturate(flame * 0.6 + temp / 1400.0);
    // Larger embers are rarer (power curve) so the shower has fine flecks + a few hero coals.
    b.size = lerp(i.size_range.x, i.size_range.y, s_rand * s_rand);
    b.temperature = lerp(i.temp_range.x, i.temp_range.y, saturate(0.35 * t_rand + 0.65 * heat_boost));
    b.color = float3(1.0, 0.35, 0.05);
    b.emission = i.emission_scale * lerp(0.6, 1.5, t_rand);
    return b;
}
