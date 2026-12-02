import vork;

struct Inputs {};

Closure surface(ShadingContext ctx, Inputs i) {
    Closure c = {};
    let uv = ctx.TEXCOORD_0;
    let stripe = step(0.5, frac((uv.x + uv.y * 0.2) * 8.));
    c.base_color = lerp(float3(0.035, 0.08, 0.13), float3(0.78, 0.37, 0.08), stripe);
    c.specular_roughness = 0.8;
    return c;
}
