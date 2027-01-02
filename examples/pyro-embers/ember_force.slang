import sim;

public struct Inputs {
    public float drag_min;
    public float drag_max;
    public float curl_amp;
    public float curl_freq;
    public float curl_speed;
    public float3 crosswind;
};

float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0x00ffffffu) / 16777216.0;
}

// Divergence-free two-octave curl field so embers swirl organically out of the plume.
float3 curl_turbulence(float3 pos, float t, float freq) {
    float3 q = pos * freq + float3(0.0, -t * 1.1, 0.0);
    float3 c1 = float3(
        cos(q.y + 0.7 * t) - sin(q.z - 0.5 * t),
        cos(q.z + 0.6 * t) - sin(q.x + 0.8 * t),
        cos(q.x - 0.7 * t) - sin(q.y + 0.4 * t)
    );
    float3 q2 = pos * (freq * 2.13) + float3(1.7, -t * 2.3, -2.1);
    float3 c2 = float3(
        cos(q2.y - 1.3 * t) - sin(q2.z + 1.1 * t),
        cos(q2.z - 0.9 * t) - sin(q2.x - 1.4 * t),
        cos(q2.x + 1.2 * t) - sin(q2.y - 1.0 * t)
    );
    return c1 * 0.65 + c2 * 0.35;
}

public float3 force(Point p, Inputs i) {
    FieldStencil s = field_stencil(p.position, domain_load(0), domain_load(1), shape_load(0));
    float3 wind = 0.0;
    for (uint k = 0u; k < 8u; ++k) {
        int3 c = s.cell(k);
        if (!s.contains(c)) continue;
        uint row = pages_load(s.tile(c));
        if (row == 0xffffffffu) continue;
        wind += s.weight(k) * flow_load(s.index(c, row));
    }
    float drag = lerp(i.drag_min, i.drag_max, hash01(p.id ^ 0x27d4eb2du));
    float3 swirl = curl_turbulence(p.position, p.time * i.curl_speed, i.curl_freq) * i.curl_amp;
    return drag * (wind + i.crosswind - p.velocity) + swirl;
}
