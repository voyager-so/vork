import vork;
import std.color;

struct Inputs {
    Attribute<float> age;
    Attribute<float> temperature;
    Attribute<float> radiance;
    float lifetime = 2.0;
    float cooling = 0.85;
    float strength = 120.0;
    float ambient = 293.15;
};

Closure surface(ShadingContext ctx, Inputs i) {
    float age = max(0.0, read_attribute(i.age, ctx).value);
    float t0 = read_attribute(i.temperature, ctx).value;
    float mult = max(0.0, read_attribute(i.radiance, ctx).value);

    // Radiative and convective cooling from birth temperature toward ambient air.
    float temp = i.ambient + max(0.0, t0 - i.ambient) * exp(-i.cooling * age);
    float hot = smoothstep(640.0, 1020.0, temp);
    float ratio = temp / 1500.0;
    float life_fade = smoothstep(i.lifetime, i.lifetime * 0.78, age);
    // Subtle oxygen-draft flicker as the ember tumbles in turbulent air.
    float flicker = 0.80 + 0.20 * sin(age * 21.0 + t0 * 0.13);

    Closure result = {};
    result.base_weight = 1.0;
    result.base_color = float3(0.025, 0.022, 0.020);
    result.specular_weight = 0.08;
    result.specular_roughness = 0.85;
    result.emission_color = blackbody(max(temp, 650.0));
    result.emission_luminance = i.strength * mult * hot * life_fade * flicker
                              * (ratio * ratio * ratio * ratio);
    return result;
}
