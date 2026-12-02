import vork;
import std.texture;

struct Inputs {
    Image map;
    float2 repeat = float2(1.);
    float angle = 0.; // Radians in UV space.
    bool normal_map = false;
};

float2 rotate_uv(float2 uv, float angle) {
    let c = cos(angle);
    let s = sin(angle);
    return float2(c * uv.x - s * uv.y, s * uv.x + c * uv.y);
}

Closure surface(ShadingContext ctx, Inputs i) {
    let uv = rotate_uv((ctx.TEXCOORD_0 - 0.5) * i.repeat, i.angle) + 0.5;
    let dx = rotate_uv(ctx.duv_dx[0] * i.repeat, i.angle);
    let dy = rotate_uv(ctx.duv_dy[0] * i.repeat, i.angle);
    let footprint = texture_footprint(uv, dx, dy, ctx);
    Closure c = {};
    if (i.normal_map) {
        float2 variance;
        c.geometry_normal = texture_normal(i.map, footprint, ctx, float3(1.), true, variance);
        c.base_color = float3(0.2, 0.33, 0.4);
        c.specular_roughness = filtered_ggx_roughness(0.34, variance);
    } else {
        c.base_color = texture_sample(i.map, footprint, ctx).rgb;
        c.specular_roughness = 0.75;
    }
    return c;
}
