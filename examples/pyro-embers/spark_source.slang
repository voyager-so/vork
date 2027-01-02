import sim;

public struct Inputs {
    public float3 origin;
    public float3 origin_spread;
    public float3 axis;
    public float cone_cos;
    public float2 speed;
    public float2 size_range;
    public float2 temp_range;
    public float start_time;
    public float burst_duration;
    public float tail_probability;
};

float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0x00ffffffu) / 16777216.0;
}

public ParticleBirth source(Point p, Inputs i) {
    ParticleBirth b = {};
    float dt_hit = p.time - i.start_time;
    if (dt_hit < 0.0) {
        b.active = false;
        return b;
    }
    if (i.burst_duration > 0.0) {
        float prob = dt_hit <= i.burst_duration
            ? exp(-2.4 * dt_hit / i.burst_duration)
            : i.tail_probability * exp(-3.0 * (dt_hit - i.burst_duration));
        if (hash01(p.id ^ 0x517cc1b7u) > prob) {
            b.active = false;
            return b;
        }
    }

    float3 u = float3(hash01(5u * p.id), hash01(5u * p.id + 1u), hash01(5u * p.id + 2u));
    float cos_t = lerp(i.cone_cos, 1.0, u.x);
    float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    float phi = 6.28318530718 * u.y;
    float3 ax = normalize(i.axis);
    float3 helper = abs(ax.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 right = normalize(cross(ax, helper));
    float3 up = cross(right, ax);
    float3 dir = ax * cos_t + sin_t * (cos(phi) * right + sin(phi) * up);

    float3 offset = (float3(hash01(5u * p.id + 3u), hash01(5u * p.id + 4u), hash01(7u * p.id + 9u)) - 0.5)
                  * i.origin_spread;
    float spd = lerp(i.speed.x, i.speed.y, pow(u.z, 0.7));
    float heat_r = hash01(p.id ^ 0xa5a5a5a5u);

    b.active = true;
    b.position = i.origin + offset;
    b.velocity = dir * spd;
    b.size = lerp(i.size_range.x, i.size_range.y, hash01(p.id ^ 0x1b873593u));
    b.temperature = lerp(i.temp_range.x, i.temp_range.y, heat_r);
    b.color = float3(1.0, 0.72, 0.35);
    b.emission = lerp(0.55, 1.8, heat_r * heat_r);
    return b;
}
