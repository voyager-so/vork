import sim;

public struct Inputs {
    public float swirl_amp;
    public float lift;
};

float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0x00ffffffu) / 16777216.0;
}

// Slight aerodynamic wander and thermal lift characteristic of burning iron filings.
public float3 force(Point p, Inputs i) {
    float phase = hash01(p.id ^ 0x6c8e9cf5u) * 6.2831853;
    float t = p.time * 14.0 + phase;
    float3 wander = float3(sin(t), 0.35 * cos(t * 1.3), cos(t * 0.9)) * i.swirl_amp;
    return wander + float3(0.0, i.lift, 0.0);
}
