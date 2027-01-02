#!/usr/bin/env python3
"""Generate a forge at night with hammer sparks and hearth fire embers.

Demonstrates:
- Fast, bright hammer impact sparks from sim/particles + 3-segment curved streak pass
- Sparks rebounding off both the forged steel anvil and flagstone floor (shared pass_index)
- Background brick coal hearth with sim/smoke fire and rising cooling embers
- Glowing incandescent steel billet motivating the close anvil lighting
- Continuous streaks with motion blur + std/bloom in both std/path and std/final
"""

import math

from common import (
    add_bloom_compositor,
    add_ember_material,
    add_spark_streaks,
    displaced_rock,
    read_shader,
    sim_build,
    smoke_field_inputs,
    write_scene_cli,
)

ANVIL_SHADER = """
import vork;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float wear = smoothstep(0.82, 0.855, p.y);
    float pits = 0.5 + 0.5 * sin(p.x * 65.0 + cos(p.z * 58.0)) * sin(p.y * 71.0);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_metalness = lerp(0.88, 0.96, wear);
    res.base_color = lerp(float3(0.065, 0.064, 0.068), float3(0.24, 0.24, 0.25), wear);
    res.specular_weight = 1.0;
    res.specular_roughness = lerp(0.56 + 0.14 * pits, 0.26 + 0.08 * pits, wear);
    return res;
}
"""

BILLET_SHADER = """
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    // Hot struck zone near x=0 cools smoothly toward the forged tang ends.
    float dist = abs(p.x);
    float scale = 0.5 + 0.5 * sin(p.x * 95.0 + cos(p.z * 88.0) * 1.5);
    float temp = lerp(1520.0, 960.0, smoothstep(0.02, 0.125, dist)) - 85.0 * scale;
    float ratio = temp / 1500.0;
    Closure res = {};
    res.base_weight = 1.0;
    res.base_metalness = 0.82;
    res.base_color = float3(0.05, 0.045, 0.045);
    res.specular_weight = 0.8;
    res.specular_roughness = 0.45;
    res.emission_color = blackbody(max(temp, 800.0));
    res.emission_luminance = 4.5 * smoothstep(780.0, 1150.0, temp)
                           * (ratio * ratio * ratio * ratio);
    return res;
}
"""

STONE_FLOOR_SHADER = """
import vork;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float2 xz = c.POSITION.xz;
    float2 tile = abs(frac(xz * 1.8) - 0.5);
    float joint = smoothstep(0.45, 0.49, max(tile.x, tile.y));
    float grain = 0.5 + 0.5 * sin(xz.x * 23.0 + cos(xz.y * 19.0)) * cos(xz.y * 27.0);
    float3 slab = lerp(float3(0.055, 0.052, 0.050), float3(0.095, 0.088, 0.082), grain);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = lerp(slab, float3(0.02, 0.018, 0.017), joint);
    res.specular_weight = 0.25;
    res.specular_roughness = lerp(0.55, 0.88, joint * 0.7 + grain * 0.3);
    return res;
}
"""

BRICK_SHADER = """
import vork;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float row = floor(p.y * 12.0);
    float bx = frac(p.x * 4.5 + 0.5 * frac(row * 0.5));
    float by = frac(p.y * 12.0);
    float mortar = max(smoothstep(0.92, 0.98, bx) + smoothstep(0.08, 0.02, bx),
                       smoothstep(0.88, 0.96, by) + smoothstep(0.12, 0.04, by));
    float soot = smoothstep(1.6, 0.9, p.y) * smoothstep(1.2, 0.2, abs(p.x));
    float3 brick = float3(0.13, 0.052, 0.036) * (0.8 + 0.35 * sin(row * 3.7 + floor(p.x * 4.5) * 5.3));
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = lerp(brick, float3(0.045, 0.042, 0.038), saturate(mortar + soot * 0.55));
    res.specular_weight = 0.14;
    res.specular_roughness = 0.84;
    return res;
}
"""

HEARTH_COALS_SHADER = """
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float pat = 0.5 + 0.5 * sin(p.x * 38.0 + cos(p.z * 34.0) * 1.9) * cos(p.z * 41.0);
    float r = length(p.xz - float2(-0.15, -1.55));
    float hot = smoothstep(0.42, 0.06, r) * smoothstep(0.20, 0.85, pat);
    float temp = lerp(900.0, 1720.0, hot);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = float3(0.015, 0.014, 0.014);
    res.specular_roughness = 0.9;
    res.emission_color = blackbody(temp);
    res.emission_luminance = 5.5 * hot * hot;
    return res;
}
"""


def build_scene(*, width=1280, height=720, resolution=(44, 68, 44)):
    scene = {
        "version": 2,
        "geometry": {},
        "programs": {
            "anvil_prog": {"source": ANVIL_SHADER},
            "billet_prog": {"source": BILLET_SHADER},
            "floor_prog": {"source": STONE_FLOOR_SHADER},
            "brick_prog": {"source": BRICK_SHADER},
            "coals_prog": {"source": HEARTH_COALS_SHADER},
            "fire_look_prog": {"source": read_shader("fire_medium.slang")},
            "ember_source": {"source": read_shader("ember_source.slang")},
            "ember_force": {"source": read_shader("ember_force.slang")},
            "spark_source": {"source": read_shader("spark_source.slang")},
            "spark_force": {"source": read_shader("spark_force.slang")},
        },
        "materials": {
            "anvil_mat": {"program": "anvil_prog"},
            "billet_mat": {"program": "billet_prog"},
            "floor_mat": {"program": "floor_prog"},
            "brick_mat": {"program": "brick_prog"},
            "coals_mat": {"program": "coals_prog"},
            "oak_mat": {"inputs": {"base_color": [0.085, 0.052, 0.030], "specular_roughness": 0.78}},
            "handle_mat": {"inputs": {"base_color": [0.16, 0.10, 0.055], "specular_roughness": 0.65}},
            "iron_dark": {"inputs": {"base_color": [0.045, 0.045, 0.048], "base_metalness": 0.85, "specular_roughness": 0.62}},
            "fire_look": {
                "program": "fire_look_prog",
                "inputs": {
                    "density": {"grid": "hearth_density"},
                    "temperature": {"grid": "hearth_temperature"},
                    "flame": {"grid": "hearth_flame"},
                    "extinction": 2.4,
                    "soot_albedo": 0.20,
                    "soot_strength": 0.35,
                    "flame_strength": 2.2,
                },
            },
        },
        "nodes": [],
        "composition": {"space": "3d", "view": {"program": "std/standard"}},
        "render": {
            "camera": "cam",
            "resolution": [width, height],
            "fps": 24,
            "duration": 2.0,
            "motion_blur": {"shutter": 0.5},
        },
    }

    nodes = scene["nodes"]
    # Flagstone smithy floor & walls. Floor and anvil share pass_index = 10 for spark rebounds.
    nodes.extend([
        {
            "type": "mesh", "name": "floor", "pass_index": 10,
            "geometry": {"std": "box", "size": [10.0, 0.1, 10.0]},
            "translation": [0.0, -0.05, 0.0], "materials": ["floor_mat"],
        },
        {
            "type": "mesh", "name": "back_wall",
            "geometry": {"std": "box", "size": [10.0, 4.0, 0.2]},
            "translation": [0.0, 2.0, -2.35], "materials": ["brick_mat"],
        },
        {
            "type": "mesh", "name": "left_wall",
            "geometry": {"std": "box", "size": [0.2, 4.0, 8.0]},
            "translation": [-2.8, 2.0, 0.0], "materials": ["brick_mat"],
        },
        # Oak anvil stump (y: 0..0.58)
        {
            "type": "mesh", "name": "anvil_stump", "pass_index": 10,
            "geometry": {"std": "cylinder", "radius": 0.27, "height": 0.58, "segments": 20},
            "translation": [0.0, 0.29, 0.0], "materials": ["oak_mat"],
        },
        # Iron hoop around stump
        {
            "type": "mesh", "name": "stump_hoop",
            "geometry": {"std": "cylinder", "radius": 0.276, "height": 0.045, "segments": 24},
            "translation": [0.0, 0.48, 0.0], "materials": ["iron_dark"],
        },
        # London-pattern anvil (face top at y = 0.86)
        {
            "type": "mesh", "name": "anvil_base", "pass_index": 10,
            "geometry": {"std": "box", "size": [0.36, 0.07, 0.24]},
            "translation": [0.0, 0.615, 0.0], "materials": ["anvil_mat"],
        },
        {
            "type": "mesh", "name": "anvil_waist", "pass_index": 10,
            "geometry": {"std": "box", "size": [0.24, 0.12, 0.14]},
            "translation": [0.0, 0.71, 0.0], "materials": ["anvil_mat"],
        },
        {
            "type": "mesh", "name": "anvil_face", "pass_index": 10,
            "geometry": {"std": "box", "size": [0.44, 0.09, 0.15]},
            "translation": [0.02, 0.815, 0.0], "materials": ["anvil_mat"],
        },
        # Conical horn pointing -X
        {
            "type": "mesh", "name": "anvil_horn", "pass_index": 10,
            "geometry": {"std": "cylinder", "radius": 0.052, "height": 0.22, "segments": 16},
            "translation": [-0.28, 0.81, 0.0],
            "rotation": [0.0, 0.0, math.sin(math.pi * 0.25), math.cos(math.pi * 0.25)],
            "scale": [0.85, 1.0, 0.85],
            "materials": ["anvil_mat"],
        },
        # Glowing hot steel billet resting on the anvil face (y: 0.86..0.884)
        {
            "type": "mesh", "name": "billet",
            "geometry": {"std": "box", "size": [0.24, 0.024, 0.044]},
            "translation": [0.01, 0.872, 0.0],
            "rotation": [0.0, math.sin(0.08), 0.0, math.cos(0.08)],
            "materials": ["billet_mat"],
        },
        # Forging hammer poised right above the strike zone
        {
            "type": "mesh", "name": "hammer_head",
            "geometry": {"std": "box", "size": [0.056, 0.115, 0.056]},
            "translation": [-0.01, 0.955, -0.01],
            "rotation": [0.0, 0.0, math.sin(-0.11), math.cos(-0.11)],
            "materials": ["anvil_mat"],
        },
        {
            "type": "mesh", "name": "hammer_handle",
            "geometry": {"std": "cylinder", "radius": 0.016, "height": 0.36, "segments": 12},
            "translation": [0.16, 0.99, -0.01],
            "rotation": [0.0, 0.0, math.sin(math.pi * 0.23), math.cos(math.pi * 0.23)],
            "materials": ["handle_mat"],
        },
        # Background brick coal forge hearth + chimney hood
        {
            "type": "mesh", "name": "hearth_base",
            "geometry": {"std": "box", "size": [1.35, 0.86, 0.92]},
            "translation": [-0.15, 0.43, -1.65], "materials": ["brick_mat"],
        },
        {
            "type": "mesh", "name": "hearth_hood",
            "geometry": {"std": "box", "size": [1.38, 0.55, 0.85]},
            "translation": [-0.15, 2.05, -1.68], "materials": ["iron_dark"],
        },
    ])

    scene["geometry"]["hearth_coals_geo"] = displaced_rock(55, radius=0.36, rings=10, segs=16)
    nodes.append({
        "type": "mesh", "name": "hearth_coals",
        "geometry": "hearth_coals_geo",
        "translation": [-0.15, 0.88, -1.55],
        "scale": [1.25, 0.25, 0.95],
        "materials": ["coals_mat"],
    })

    # Camera + motivated billet & hearth lighting + faint cool rim moonlight.
    nodes.extend([
        {
            "type": "camera", "name": "cam",
            "translation": [0.84, 1.08, 1.56],
            "target": [-0.04, 0.78, -0.22],
            "material": {"program": "std/camera", "inputs": {"lens": 40.0}},
        },
        {
            "type": "light", "name": "billet_glow", "shape": "point",
            "translation": [0.0, 0.92, 0.03], "radius": 0.08,
            "energy": 2.4, "color": [1.0, 0.52, 0.15],
        },
        {
            "type": "light", "name": "hearth_glow", "shape": "point",
            "translation": [-0.15, 1.15, -1.45], "radius": 0.22,
            "energy": 6.5, "color": [1.0, 0.38, 0.08],
        },
        {
            "type": "light", "name": "smithy_rim", "shape": "environment",
            "energy": 0.010, "color": [0.22, 0.34, 0.62],
        },
    ])

    # Background hearth fire (sparse sim/smoke, exact cubic 2.5 cm cells).
    cell = 0.025
    h_size = [resolution[0] * cell, resolution[1] * cell, resolution[2] * cell]
    h_inlet = {"shape": "sphere", "center": [-0.15, 0.86 + 0.20, -1.55], "radius": 0.20, "operation": "add"}
    scene = sim_build(scene, "smoke", {
        "name": "hearth",
        "dt": 1.0 / 120.0,
        "seed": 31,
        "domain": {
            "center": [-0.15, 0.86 + h_size[1] / 2.0, -1.55],
            "size": h_size,
            "voxel_size": cell,
        },
        "sources": [
            {**h_inlet, "field": "density", "value": 0.9},
            {**h_inlet, "field": "temperature", "value": 5400.0},
            {**h_inlet, "field": "fuel", "value": 3.2},
        ],
        "cooling_rate": 1.6,
        "burn_rate": 4.2,
        "soot_yield": 0.32,
        "buoyancy": 0.0036,
        "shaping": {
            "turbulence": {
                "swirl_size": 0.35,
                "amplitude": 1.25,
                "threshold_field": "density",
                "threshold": 0.01,
            }
        },
        "boundary": "closed",
        "expansion": 0.0,
    })
    next(n for n in scene["nodes"] if n.get("name") == "hearth_volume")["materials"] = ["fire_look"]

    # Rising hearth embers riding the coal fire into the forge hood.
    h_fields = smoke_field_inputs("hearth")
    scene = sim_build(scene, "particles", {
        "name": "hearth_embers",
        "dt": "1/120",
        "rate": 650,
        "lifetime": 1.6,
        "velocity": [0.0, 0.2, 0.0],
        "gravity": [0.0, -0.28, 0.0],
        "drag": 0.5,
        "source": {
            "program": "ember_source",
            "inputs": {
                **h_fields,
                "box_center": [-0.15, 1.15, -1.55],
                "box_size": [0.55, 0.45, 0.55],
                "min_flame": 0.04,
                "min_temp": 450.0,
                "size_range": [0.0018, 0.0040],
                "temp_range": [1400.0, 2100.0],
                "lift": 0.3,
                "jitter": 0.35,
                "emission_scale": 1.0,
            },
        },
        "force": {
            "program": "ember_force",
            "inputs": {
                "domain": {"buffer": "hearth_domain"},
                "shape": {"buffer": "hearth_shape"},
                "pages": {"buffer": "hearth_page"},
                "flow": {"buffer": "hearth_velocity_centred"},
                "drag_min": 2.4,
                "drag_max": 5.8,
                "curl_amp": 2.0,
                "curl_freq": 3.5,
                "curl_speed": 1.0,
                "crosswind": [0.05, 0.0, 0.12],
            },
        },
    })
    add_ember_material(scene, "hearth_embers", lifetime=1.6, cooling=0.95, strength=38.0)

    # Hammer impact sparks bursting off the glowing billet and bouncing off anvil & floor.
    scene = sim_build(scene, "particles", {
        "name": "sparks",
        "dt": "1/120",
        "rate": 1800,
        "lifetime": 0.85,
        "velocity": [0.0, 0.0, 0.0],
        "gravity": [0.0, -9.81, 0.0],
        "drag": 0.45,
        "collider": {"object": 10, "response": "bounce", "restitution": 0.60},
        "source": {
            "program": "spark_source",
            "inputs": {
                "origin": [0.0, 0.888, 0.01],
                "origin_spread": [0.045, 0.010, 0.030],
                "axis": [0.22, 0.30, 0.92],
                "cone_cos": -0.20,
                "speed": [2.2, 7.6],
                "size_range": [0.0007, 0.0014],
                "temp_range": [2300.0, 3400.0],
                "start_time": 0.72,
                "burst_duration": 0.16,
                "tail_probability": 0.10,
            },
        },
        "force": {
            "program": "spark_force",
            "inputs": {
                "swirl_amp": 2.0,
                "lift": 0.40,
            },
        },
    })
    add_spark_streaks(scene, "sparks", lifetime=0.85, cooling=2.1, strength=18.0, width_scale=0.85, min_length=0.004)
    add_bloom_compositor(scene, threshold=1.8, strength=0.05)
    return scene


def main():
    write_scene_cli(build_scene, __doc__)


if __name__ == "__main__":
    main()
