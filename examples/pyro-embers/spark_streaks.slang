import vork;

// Post-step simulation pass reading sim/particles state buffers read-only and
// publishing 3-segment tapered streak instances that bend crisply at bounces.
struct Inputs {
    uint capacity;
    float width_scale;
    float min_length;
};

void compute(ComputeContext c, Inputs i) {
    uint slot = c.id.x;
    if (slot >= i.capacity) return;

    uint is_alive = alive_load(slot);
    uint pid = id_load(slot);
    float3 pos = position_load(slot);
    float age = age_load(slot);
    float radius = size_load(slot);
    float temp = temperature_load(slot);
    float mult = emission_load(slot);

    if (is_alive == 0u || radius <= 0.0) {
        prev_id_store(slot, 0xffffffffu);
        for (uint seg = 0u; seg < 3u; ++seg) {
            uint row = slot * 3u + seg;
            rotation_store(row, float4(0.0, 0.0, 0.0, 1.0));
            scale_store(row, float3(0.0));
        }
        return;
    }

    uint last_id = prev_id_load(slot);
    float3 p1, p2, p3;
    if (last_id != pid || age == 0.0) {
        // Fresh birth or slot reuse: seed short streak behind initial velocity.
        float3 v = velocity_load(slot);
        float3 step_back = v * max(c.dt, 1.0 / 120.0);
        p1 = pos - step_back * 0.4;
        p2 = p1;
        p3 = p1;
    } else {
        p3 = prev2_load(slot);
        p2 = prev1_load(slot);
        p1 = prev0_load(slot);
    }
    prev_id_store(slot, pid);
    prev0_store(slot, pos);
    prev1_store(slot, p1);
    prev2_store(slot, p2);

    float diameter = max(radius * 2.0 * i.width_scale, 0.0005);
    float3 pts[4] = { pos, p1, p2, p3 };
    for (uint seg = 0u; seg < 3u; ++seg) {
        uint row = slot * 3u + seg;
        float3 head = pts[seg];
        float3 tail = pts[seg + 1u];
        float3 delta = tail - head;
        float span = length(delta);
        if (span < 1e-6) {
            rotation_store(row, float4(0.0, 0.0, 0.0, 1.0));
            scale_store(row, float3(0.0));
            continue;
        }
        float3 dir = delta / span;
        float draw_len = max(span, i.min_length);
        float4 q = float4(cross(float3(0.0, 0.0, 1.0), dir), 1.0 + dir.z);
        float4 rot = length(q) > 1e-5 ? normalize(q) : float4(0.0, 1.0, 0.0, 0.0);
        float taper = 1.0 - float(seg) * 0.25;
        translation_store(row, head);
        rotation_store(row, rot);
        scale_store(row, float3(diameter * taper, diameter * taper, draw_len));
        heat_store(row, float4(age, temp, float(seg), mult));
    }
}
