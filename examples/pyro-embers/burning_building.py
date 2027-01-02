#!/usr/bin/env python3
"""Generate a burning building facade at night with roaring window flames and ember shower.

Demonstrates:
- Multi-window fire and billowing dark smoke plumes via sim/smoke
- Large-scale wind-blown ember shower born inside hot window flames (field_stencil)
- Embers carried by smoke updraft + crosswind + curl eddies across the facade and street
- Blackbody cooling and dimming over lifetime + extinguishing on impact (collider die)
- Smooth sub-tick velocity motion blur + std/bloom in both std/path and std/final
"""

from common import (
    add_bloom_compositor,
    add_ember_material,
    read_shader,
    sim_build,
    smoke_field_inputs,
    write_scene_cli,
)

WINDOW_FIRE_SOURCE = """
import sim;

public struct Inputs {
    public float rate_scale = 1.0;
};

float plume_mask(float3 p, float3 center, float3 half_ext) {
    float3 d = (p - center) / half_ext;
    return exp(-dot(d, d) * 1.4);
}

public SmokeRate source(Cell c, Inputs i) {
    float3 p = c.position;
    float w1 = plume_mask(p, float3(-1.35, 1.95, 0.25), float3(0.45, 0.50, 0.42));
    float w2 = plume_mask(p, float3(1.35, 1.95, 0.25), float3(0.48, 0.52, 0.42));
    float w3 = plume_mask(p, float3(-1.35, 4.45, 0.22), float3(0.36, 0.40, 0.36));
    float wobble = 0.78 + 0.22 * sin(c.time * 5.3 + p.x * 2.1 + p.y * 1.7);
    float m = saturate(w1 + w2 + 0.75 * w3) * wobble * i.rate_scale;
    float heat = c.dt > 0.0 ? max(0.0, (1250.0 - c.temperature) * min(35.0, 1.0 / c.dt)) : 0.0;
    SmokeRate r = { 1.4 * m, heat * m, 3.2 * m };
    return r;
}
"""

WINDOW_FIRE_FORCE = """
import sim;

public struct Inputs {
    public float buoyancy = 0.0042;
    public float wind_x = 1.35;
    public float push_z = 2.6;
};

public float3 force(Cell c, Inputs i) {
    float3 p = c.position;
    float up = i.buoyancy * max(c.temperature, 0.0) - 0.08 * c.density;
    // Outward draft jet pushing flames clear of the window lintels.
    float out_jet = exp(-pow((p.z - 0.25) / 0.55, 2.0)) * smoothstep(200.0, 900.0, c.temperature);
    float swirl = sin(p.y * 1.6 - c.time * 3.2 + p.x * 1.1) * 1.4 * saturate(c.density + c.temperature / 600.0);
    float cross_w = i.wind_x * smoothstep(0.6, 2.8, p.y) * smoothstep(-0.1, 0.6, p.z);
    return float3(cross_w + swirl, up, i.push_z * out_jet + 0.35 * cos(p.y * 1.4 + c.time * 2.7));
}
"""

FACADE_BRICK_SHADER = """
import vork;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float row = floor(p.y * 11.0);
    float bx = frac(p.x * 4.0 + 0.5 * frac(row * 0.5));
    float by = frac(p.y * 11.0);
    float mortar = max(smoothstep(0.92, 0.98, bx) + smoothstep(0.08, 0.02, bx),
                       smoothstep(0.88, 0.96, by) + smoothstep(0.12, 0.04, by));
    // Charred scorch plumes rising above each burning window.
    float scorch1 = exp(-pow((p.x + 1.35) / 0.85, 2.0)) * smoothstep(1.8, 3.6, p.y);
    float scorch2 = exp(-pow((p.x - 1.35) / 0.85, 2.0)) * smoothstep(1.8, 3.8, p.y);
    float scorch = saturate(scorch1 + scorch2) * 0.75;
    float var = 0.78 + 0.32 * sin(row * 4.1 + floor(p.x * 4.0) * 6.7);
    float3 brick = float3(0.14, 0.052, 0.036) * var;
    float3 col = lerp(brick, float3(0.055, 0.050, 0.046), saturate(mortar));
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = lerp(col, float3(0.014, 0.013, 0.013), scorch);
    res.specular_weight = 0.15;
    res.specular_roughness = lerp(0.82, 0.95, scorch);
    return res;
}
"""

WET_STREET_SHADER = """
import vork;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float2 xz = c.POSITION.xz;
    float p1 = 0.5 + 0.5 * sin(xz.x * 1.4 + cos(xz.y * 1.1) * 1.6) * cos(xz.y * 1.3);
    float p2 = 0.5 + 0.5 * sin(xz.x * 8.5 + xz.y * 7.2);
    float puddle = smoothstep(0.45, 0.72, p1);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = lerp(float3(0.032, 0.034, 0.038), float3(0.014, 0.015, 0.018), puddle);
    res.specular_weight = lerp(0.35, 0.95, puddle);
    res.specular_roughness = lerp(0.42 + 0.14 * p2, 0.07 + 0.03 * p2, puddle);
    return res;
}
"""


def build_scene(*, width=1280, height=720, resolution=(64, 76, 40)):
    scene = {
        "version": 2,
        "geometry": {},
        "programs": {
            "facade_prog": {"source": FACADE_BRICK_SHADER},
            "street_prog": {"source": WET_STREET_SHADER},
            "window_source": {"source": WINDOW_FIRE_SOURCE},
            "window_force": {"source": WINDOW_FIRE_FORCE},
            "fire_look_prog": {"source": read_shader("fire_medium.slang")},
            "ember_source": {"source": read_shader("ember_source.slang")},
            "ember_force": {"source": read_shader("ember_force.slang")},
        },
        "materials": {
            "facade_mat": {"program": "facade_prog"},
            "street_mat": {"program": "street_prog"},
            "stone_trim": {"inputs": {"base_color": [0.11, 0.105, 0.098], "specular_roughness": 0.80}},
            "interior_dark": {"inputs": {"base_color": [0.015, 0.012, 0.010], "specular_roughness": 0.95}},
            "window_glow": {
                "inputs": {
                    "base_color": [0.02, 0.01, 0.005],
                    "emission_color": [1.0, 0.34, 0.05],
                    "emission_luminance": 1.6,
                }
            },
            "fire_look": {
                "program": "fire_look_prog",
                "inputs": {
                    "density": {"grid": "blaze_density"},
                    "temperature": {"grid": "blaze_temperature"},
                    "flame": {"grid": "blaze_flame"},
                    "extinction": 2.2,
                    "soot_albedo": 0.16,
                    "soot_strength": 0.42,
                    "flame_strength": 2.4,
                },
            },
        },
        "nodes": [],
        "composition": {"space": "3d", "view": {"program": "std/standard"}},
        "render": {
            "camera": "cam",
            "resolution": [width, height],
            "fps": 24,
            "duration": 3.0,
            "motion_blur": {"shutter": 0.5},
        },
    }

    nodes = scene["nodes"]
    # Wet street & sidewalk share pass_index = 10 with the facade so landing embers extinguish.
    nodes.extend([
        {
            "type": "mesh", "name": "street", "pass_index": 10,
            "geometry": {"std": "box", "size": [26.0, 0.1, 22.0]},
            "translation": [0.0, -0.05, 5.0], "materials": ["street_mat"],
        },
        {
            "type": "mesh", "name": "sidewalk", "pass_index": 10,
            "geometry": {"std": "box", "size": [14.0, 0.16, 2.2]},
            "translation": [0.0, 0.08, 0.9], "materials": ["stone_trim"],
        },
        # Recessed burning interior backing box behind the facade
        {
            "type": "mesh", "name": "interior_back",
            "geometry": {"std": "box", "size": [7.6, 8.2, 0.2]},
            "translation": [0.0, 4.1, -1.6], "materials": ["interior_dark"],
        },
        # Glowing interior back walls visible through the three burning windows
        {
            "type": "mesh", "name": "room_glow_1",
            "geometry": {"std": "box", "size": [1.3, 1.8, 0.08]},
            "translation": [-1.35, 2.1, -1.42], "materials": ["window_glow"],
        },
        {
            "type": "mesh", "name": "room_glow_2",
            "geometry": {"std": "box", "size": [1.3, 1.8, 0.08]},
            "translation": [1.35, 2.1, -1.42], "materials": ["window_glow"],
        },
        {
            "type": "mesh", "name": "room_glow_3",
            "geometry": {"std": "box", "size": [1.3, 1.7, 0.08]},
            "translation": [-1.35, 4.65, -1.42], "materials": ["window_glow"],
        },
    ])

    # Brick facade piers & spandrels framing 4 real recessed window openings:
    # Windows at x = -1.35 and +1.35, width = 1.2 m (x in [-1.95,-0.75] and [0.75,1.95])
    # Floor 1 openings: y in [1.2, 2.9]; Floor 2 openings: y in [3.8, 5.4].
    facade_pieces = [
        ("pier_left", [-3.0, 4.2, -0.2], [2.1, 8.4, 0.4]),
        ("pier_mid", [0.0, 4.2, -0.2], [1.5, 8.4, 0.4]),
        ("pier_right", [3.0, 4.2, -0.2], [2.1, 8.4, 0.4]),
        ("spandrel_base", [0.0, 0.6, -0.2], [8.1, 1.2, 0.4]),
        ("spandrel_mid", [0.0, 3.35, -0.2], [8.1, 0.9, 0.4]),
        ("spandrel_top", [0.0, 6.9, -0.2], [8.1, 3.0, 0.4]),
    ]
    for pname, pos, sz in facade_pieces:
        nodes.append({
            "type": "mesh", "name": pname, "pass_index": 10,
            "geometry": {"std": "box", "size": sz},
            "translation": pos, "materials": ["facade_mat"],
        })

    # Stone sills, lintels and roof cornice for crisp architectural scale cues.
    for wx in (-1.35, 1.35):
        for wy_sill, wy_lintel in ((1.18, 2.96), (3.78, 5.46)):
            nodes.append({
                "type": "mesh", "name": f"sill_{wx}_{wy_sill}", "pass_index": 10,
                "geometry": {"std": "box", "size": [1.38, 0.10, 0.56]},
                "translation": [wx, wy_sill, -0.14], "materials": ["stone_trim"],
            })
            nodes.append({
                "type": "mesh", "name": f"lintel_{wx}_{wy_lintel}", "pass_index": 10,
                "geometry": {"std": "box", "size": [1.44, 0.16, 0.52]},
                "translation": [wx, wy_lintel, -0.16], "materials": ["stone_trim"],
            })
    nodes.append({
        "type": "mesh", "name": "cornice", "pass_index": 10,
        "geometry": {"std": "box", "size": [8.4, 0.34, 0.85]},
        "translation": [0.0, 8.35, -0.02], "materials": ["stone_trim"],
    })

    # Camera + motivated fire lights in the burning rooms + cool night sky fill.
    nodes.extend([
        {
            "type": "camera", "name": "cam",
            "translation": [4.2, 2.2, 14.4],
            "target": [0.3, 3.6, 0.0],
            "material": {"program": "std/camera", "inputs": {"lens": 34.0}},
        },
        {
            "type": "light", "name": "win_light_1", "shape": "point",
            "translation": [-1.35, 2.15, 0.15], "radius": 0.35,
            "energy": 45.0, "color": [1.0, 0.40, 0.08],
        },
        {
            "type": "light", "name": "win_light_2", "shape": "point",
            "translation": [1.35, 2.15, 0.15], "radius": 0.35,
            "energy": 52.0, "color": [1.0, 0.42, 0.09],
        },
        {
            "type": "light", "name": "win_light_3", "shape": "point",
            "translation": [-1.35, 4.65, 0.12], "radius": 0.30,
            "energy": 28.0, "color": [1.0, 0.35, 0.06],
        },
        {
            "type": "light", "name": "night_env", "shape": "environment",
            "energy": 0.010, "color": [0.20, 0.32, 0.62],
        },
    ])

    # Multi-window roaring fire & heavy smoke (sim/smoke).
    # Cubic 0.11 m cells: 64*0.11=7.04, 76*0.11=8.36, 40*0.11=4.40.
    cell = 0.11
    dom_size = [resolution[0] * cell, resolution[1] * cell, resolution[2] * cell]
    scene = sim_build(scene, "smoke", {
        "name": "blaze",
        "dt": 1.0 / 120.0,
        "seed": 41,
        "domain": {
            "center": [0.45, dom_size[1] / 2.0, -0.6 + dom_size[2] / 2.0],
            "size": dom_size,
            "voxel_size": cell,
        },
        "sources": [{"program": "window_source"}],
        "force": {"program": "window_force"},
        "cooling_rate": 1.05,
        "burn_rate": 3.8,
        "soot_yield": 0.42,
        "boundary": "closed",
        "expansion": 0.0,
    })
    next(n for n in scene["nodes"] if n.get("name") == "blaze_volume")["materials"] = ["fire_look"]

    # Wind-blown ember shower born inside the hot window flames, dying on street/facade contact.
    fields = smoke_field_inputs("blaze")
    scene = sim_build(scene, "particles", {
        "name": "embers",
        "dt": "1/120",
        "rate": 2400,
        "lifetime": 2.6,
        "velocity": [0.5, 0.4, 0.6],
        "gravity": [0.0, -0.55, 0.0],
        "drag": 0.35,
        "collider": {"object": 10, "response": "die"},
        "source": {
            "program": "ember_source",
            "inputs": {
                **fields,
                "box_center": [0.0, 3.1, 0.75],
                "box_size": [4.4, 4.0, 1.5],
                "min_flame": 0.03,
                "min_temp": 420.0,
                "size_range": [0.005, 0.015],
                "temp_range": [1400.0, 2150.0],
                "lift": 0.6,
                "jitter": 0.95,
                "emission_scale": 1.0,
            },
        },
        "force": {
            "program": "ember_force",
            "inputs": {
                "domain": {"buffer": "blaze_domain"},
                "shape": {"buffer": "blaze_shape"},
                "pages": {"buffer": "blaze_page"},
                "flow": {"buffer": "blaze_velocity_centred"},
                "drag_min": 1.4,
                "drag_max": 4.2,
                "curl_amp": 3.6,
                "curl_freq": 0.85,
                "curl_speed": 1.1,
                "crosswind": [1.5, 0.25, 0.75],
            },
        },
    })
    add_ember_material(scene, "embers", lifetime=2.6, cooling=0.72, strength=48.0)
    add_bloom_compositor(scene, threshold=1.7, strength=0.055)
    return scene


def main():
    write_scene_cli(build_scene, __doc__)


if __name__ == "__main__":
    main()
