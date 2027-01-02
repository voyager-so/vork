import vork;
import std.color;

struct Inputs {
    Attribute<float4> heat;
    float lifetime = 0.9;
    float cooling = 1.85;
    float strength = 380.0;
    float ambient = 293.15;
};

Closure surface(ShadingContext c, Inputs i) {
    float4 h = read_attribute(i.heat, c).value;
    float age = max(0.0, h.x);
    float t0 = h.y;
    float seg = h.z;
    float mult = max(0.0, h.w);

    float local_z = saturate(world_to_object(c, c.POSITION).z);
    float tail = seg + local_z;
    float temp = i.ambient + max(0.0, t0 - i.ambient) * exp(-i.cooling * age - 0.14 * tail);
    float hot = smoothstep(700.0, 1150.0, temp);
    float ratio = temp / 1500.0;
    float fade = smoothstep(i.lifetime, i.lifetime * 0.72, age);
    float tail_fade = exp(-0.55 * tail);

    Closure result = {};
    result.base_weight = 0.0;
    result.specular_weight = 0.0;
    result.emission_color = blackbody(max(temp, 750.0));
    result.emission_luminance = i.strength * mult * hot * fade * tail_fade
                              * min(ratio * ratio * ratio * ratio, 8.0);
    return result;
}
