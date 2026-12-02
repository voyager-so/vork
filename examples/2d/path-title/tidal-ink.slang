struct Inputs {
    float phase = 0.0;
};

float4 paint(PaintContext c, Inputs i) {
    // A wave in each letter's own UVs. Phase staggers the crest across the word.
    float surface = 0.56 + 0.16 * sin(c.uv.x * 6.283185 + i.phase - c.time * 2.4);
    float depth = c.uv.y - surface;
    float aa = max(fwidth(depth), 0.002);
    float water = smoothstep(-aa, aa, depth);
    float foam = 1.0 - smoothstep(aa, 0.024 + aa, abs(depth));
    float3 airColor = lerp(float3(0.99, 0.89, 0.69), float3(0.96, 0.65, 0.34), c.uv.y);
    float3 waterColor = lerp(float3(0.38, 0.90, 0.80), float3(0.15, 0.56, 0.62), c.uv.y);
    return float4(lerp(lerp(airColor, waterColor, water), float3(0.98, 0.99, 0.88), foam), 1);
}
