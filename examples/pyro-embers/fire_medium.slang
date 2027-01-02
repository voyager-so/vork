import std.color;
import std.grid;

struct Inputs {
    FloatGrid density;
    FloatGrid temperature;
    FloatGrid flame;
    float extinction = 2.4;
    float soot_albedo = 0.22;
    float soot_strength = 4.5;
    float flame_strength = 22.0;
    float ambient = 293.15;
};

// Kirchhoff soot emission (Planck ratio at 0.58 um) + burning flame core.
float planck_ratio(float temp) {
    float t = max(temp, 400.0);
    float p_ref = 1.0 / (exp(24807.0 / 1500.0) - 1.0);
    float p_t = 1.0 / (exp(24807.0 / t) - 1.0);
    return p_t / p_ref;
}

MediumCoefficients medium(MediumContext ctx, Inputs i) {
    float d = max(sample_grid(i.density, ctx.position), 0.0);
    float heat = max(sample_grid(i.temperature, ctx.position), 0.0);
    float burn = max(sample_grid(i.flame, ctx.position), 0.0);
    float temp = i.ambient + heat;

    MediumCoefficients m = {};
    float ext = i.extinction * d;
    float abs_coeff = ext * (1.0 - i.soot_albedo);
    m.scattering = ext * i.soot_albedo;
    m.absorption = abs_coeff;
    m.anisotropy = 0.25;

    float pr = min(planck_ratio(temp), 12.0);
    float3 bb = blackbody(max(temp, 750.0));
    float soot_emit = abs_coeff * pr * i.soot_strength;
    float flame_emit = burn * smoothstep(750.0, 1250.0, temp) * pr * i.flame_strength;
    m.emission = (soot_emit + flame_emit) * bb;
    return m;
}
