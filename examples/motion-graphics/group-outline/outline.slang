// Expand the assembled character's alpha. Preserve its colours where it already covers the page.
struct Inputs {
    float radius = 5;
    float3 ink = float3(0.16, 0.10, 0.16);
};

float4 composite(CompositeContext ctx, Inputs inputs) {
    float4 source = compositor_sample(ctx.uv);
    float coverage = source.a;
    for (int i = 0; i < 24; ++i) {
        float angle = float(i) * (6.2831853 / 24.0);
        float2 offset = inputs.radius * float2(cos(angle), sin(angle)) / ctx.size;
        coverage = max(coverage, compositor_sample(ctx.uv + offset).a);
    }
    return float4(source.rgb + inputs.ink * (coverage - source.a), coverage);
}
