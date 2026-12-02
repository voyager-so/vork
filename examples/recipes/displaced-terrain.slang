import vork;

struct Inputs { Image height; Attribute<float2> uv; };

float3 displace(DisplacementContext ctx, Inputs i) {
    let height = sample(i.height, read_attribute(i.uv, ctx), ctx).r;
    return float3(0., (height - 0.5) * 3., 0.);
}

Closure surface(ShadingContext ctx, Inputs i) {
    Closure c = {};
    c.base_color = float3(0.2, 0.3, 0.08);
    c.specular_roughness = 0.85;
    return c;
}
