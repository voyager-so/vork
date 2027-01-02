#!/usr/bin/env python3
"""Generate a forest night campfire with rising, cooling embers that land on surfaces.

Demonstrates:
- Sparse sim/smoke fire with Kirchhoff blackbody emission and dark wood soot
- sim/particles embers born where flame/temperature is hot via field_stencil
- Smoke velocity advection + 3D curl turbulence with per-ember drag variation
- Physical blackbody cooling and dimming over age via <name>_points attributes
- Surface landing and cooling on the ground, stones and logs (collider stick)
- Smooth sub-tick velocity motion blur + std/bloom in both std/path and std/final
"""

import argparse
import json
import math
from pathlib import Path

from common import (
    add_bloom_compositor,
    add_ember_material,
    displaced_rock,
    read_shader,
    rough_log,
    sim_build,
    smoke_field_inputs,
)

GROUND_SHADER = """
import vork;
struct Inputs {};
float h21(float2 p) {
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}
float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(h21(i), h21(i + float2(1, 0)), f.x),
                lerp(h21(i + float2(0, 1)), h21(i + float2(1, 1)), f.x), f.y);
}
Closure surface(ShadingContext c, Inputs i) {
    float2 xz = c.POSITION.xz;
    float r = length(xz);
    float n1 = vnoise(xz * 3.5);
    float n2 = vnoise(xz * 14.0);
    float n3 = vnoise(xz * 42.0);
    float dirt = 0.5 * n1 + 0.35 * n2 + 0.15 * n3;
    float ash = smoothstep(0.68, 0.22, r);
    float3 forest = lerp(float3(0.055, 0.042, 0.028), float3(0.11, 0.082, 0.052), dirt);
    float3 charred = lerp(float3(0.022, 0.020, 0.019), float3(0.05, 0.045, 0.042), n2);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = lerp(forest, charred, ash);
    res.specular_weight = 0.12;
    res.specular_roughness = lerp(0.82, 0.94, dirt);
    return res;
}
"""

STONE_SHADER = """
import vork;
struct Inputs {};
float h31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float g = 0.5 + 0.5 * sin(p.x * 19.0 + sin(p.z * 17.0)) * cos(p.y * 23.0);
    float soot = smoothstep(0.55, 0.30, length(p.xz));
    float3 rock = lerp(float3(0.08, 0.075, 0.070), float3(0.16, 0.145, 0.130), g);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = lerp(rock, float3(0.025, 0.023, 0.022), soot * 0.75);
    res.specular_weight = 0.18;
    res.specular_roughness = lerp(0.74, 0.92, soot);
    return res;
}
"""

LOG_SHADER = """
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float r = length(p.xz);
    float crack = sin(p.x * 48.0 + sin(p.z * 31.0) * 1.6) * sin(p.z * 52.0 + p.y * 28.0);
    float groove = smoothstep(0.45, 0.92, crack);
    float hot_zone = smoothstep(0.36, 0.06, r) * smoothstep(0.24, 0.05, p.y);
    float3 bark = lerp(float3(0.045, 0.028, 0.016), float3(0.015, 0.013, 0.012), smoothstep(0.42, 0.14, r));
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = bark;
    res.specular_weight = 0.08;
    res.specular_roughness = 0.88;
    float temp = lerp(950.0, 1550.0, groove * hot_zone);
    res.emission_color = blackbody(temp);
    res.emission_luminance = 4.5 * groove * hot_zone * hot_zone;
    return res;
}
"""

COALS_SHADER = """
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext c, Inputs i) {
    float3 p = c.POSITION;
    float r = length(p.xz);
    float pat = 0.5 + 0.5 * sin(p.x * 44.0 + cos(p.z * 39.0) * 1.8) * cos(p.z * 47.0 - sin(p.x * 35.0));
    float bed = smoothstep(0.34, 0.05, r);
    float hot = bed * smoothstep(0.25, 0.88, pat);
    float temp = lerp(850.0, 1650.0, hot);
    Closure res = {};
    res.base_weight = 1.0;
    res.base_color = float3(0.018, 0.016, 0.015);
    res.specular_weight = 0.05;
    res.specular_roughness = 0.92;
    res.emission_color = blackbody(temp);
    res.emission_luminance = 6.5 * hot * hot;
    return res;
}
"""


def build_scene(*, width=1280, height=720, resolution=(56, 96, 56), collider_response="stick"):
    scene = {
        "version": 2,
        "geometry": {},
        "programs": {
            "ground_prog": {"source": GROUND_SHADER},
            "stone_prog": {"source": STONE_SHADER},
            "log_prog": {"source": LOG_SHADER},
            "coals_prog": {"source": COALS_SHADER},
            "fire_look_prog": {"source": read_shader("fire_medium.slang")},
            "ember_source": {"source": read_shader("ember_source.slang")},
            "ember_force": {"source": read_shader("ember_force.slang")},
        },
        "materials": {
            "ground_mat": {"program": "ground_prog"},
            "stone_mat": {"program": "stone_prog"},
            "log_mat": {"program": "log_prog"},
            "coals_mat": {"program": "coals_prog"},
            "bark_bg": {"inputs": {"base_color": [0.045, 0.032, 0.022], "specular_roughness": 0.92}},
            "fire_look": {
                "program": "fire_look_prog",
                "inputs": {
                    "density": {"grid": "fire_density"},
                    "temperature": {"grid": "fire_temperature"},
                    "flame": {"grid": "fire_flame"},
                    "extinction": 2.6,
                    "soot_albedo": 0.18,
                    "soot_strength": 0.32,
                    "flame_strength": 2.0,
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
    # Forest floor and firepit collider group share pass_index = 10.
    nodes.append({
        "type": "mesh",
        "name": "ground",
        "pass_index": 10,
        "geometry": {"std": "box", "size": [18.0, 0.1, 18.0]},
        "translation": [0.0, -0.05, 0.0],
        "materials": ["ground_mat"],
    })
    # Glowing coal bed mound in the pit center.
    scene["geometry"]["coals_mound"] = displaced_rock(77, radius=0.30, rings=10, segs=18)
    nodes.append({
        "type": "mesh",
        "name": "coals",
        "pass_index": 10,
        "geometry": "coals_mound",
        "translation": [0.0, 0.01, 0.0],
        "scale": [1.1, 0.28, 1.05],
        "materials": ["coals_mat"],
    })

    # Ring of 11 irregular stones around the firepit.
    for idx in range(11):
        angle = idx * math.tau / 11.0 + 0.15
        dist = 0.50 + 0.04 * math.sin(idx * 2.7)
        rad = 0.085 + 0.028 * ((idx * 37) % 10) / 10.0
        gname = f"stone_{idx}"
        scene["geometry"][gname] = displaced_rock(idx * 13 + 3, radius=rad)
        yaw = angle * 0.5
        nodes.append({
            "type": "mesh",
            "name": gname,
            "pass_index": 10,
            "geometry": gname,
            "translation": [math.cos(angle) * dist, rad * 0.36, math.sin(angle) * dist],
            "rotation": [0.0, math.sin(yaw), 0.0, math.cos(yaw)],
            "materials": ["stone_mat"],
        })

    # Four gnarled crossed firewood logs resting over the coal bed.
    log_specs = [
        ("log_0", 0.78, 0.064, [-0.04, 0.09, 0.04], 0.38, 0.16),
        ("log_1", 0.74, 0.060, [0.05, 0.11, -0.03], -0.45, -0.18),
        ("log_2", 0.68, 0.055, [0.02, 0.13, 0.06], 1.28, 0.20),
        ("log_3", 0.64, 0.052, [-0.06, 0.07, -0.07], -1.18, -0.12),
    ]
    for idx, (lname, length, radius, pos, yaw, pitch) in enumerate(log_specs):
        scene["geometry"][lname] = rough_log(idx * 7 + 1, length=length, radius=radius)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        # q = q_y * q_z
        q = [sy * sp, sy * cp, cy * sp, cy * cp]
        nodes.append({
            "type": "mesh",
            "name": lname,
            "pass_index": 10,
            "geometry": lname,
            "translation": pos,
            "rotation": q,
            "materials": ["log_mat"],
        })

    # Background pine trunks catching firelight.
    for idx in range(8):
        ang = -2.2 + idx * 0.64
        dist = 3.8 + (idx % 3) * 1.1
        rad = 0.18 + (idx % 4) * 0.04
        nodes.append({
            "type": "mesh",
            "name": f"pine_{idx}",
            "geometry": {"std": "cylinder", "radius": rad, "height": 5.0, "segments": 14},
            "translation": [math.sin(ang) * dist, 2.5, -math.cos(ang) * dist],
            "materials": ["bark_bg"],
        })

    # Camera + motivated firelight fill + faint night moonlight.
    nodes.extend([
        {
            "type": "camera",
            "name": "cam",
            "translation": [0.28, 0.72, 2.75],
            "target": [0.04, 0.56, 0.0],
            "material": {"program": "std/camera", "inputs": {"lens": 42.0}},
        },
        {
            "type": "light",
            "name": "fire_fill",
            "shape": "point",
            "translation": [0.0, 0.28, 0.0],
            "radius": 0.18,
            "energy": 4.2,
            "color": [1.0, 0.42, 0.10],
        },
        {
            "type": "light",
            "name": "night_sky",
            "shape": "environment",
            "energy": 0.008,
            "color": [0.24, 0.36, 0.68],
        },
    ])

    # Sparse sim/smoke fire (unified schema: cubic 2.5 cm cells).
    size = [1.4, 2.4, 1.4]
    voxel_size = size[0] / resolution[0]
    inlet = {"shape": "sphere", "center": [0.0, 0.22, 0.0], "radius": 0.22, "operation": "add"}
    scene = sim_build(scene, "smoke", {
        "name": "fire",
        "dt": 1.0 / 120.0,
        "seed": 19,
        "domain": {"center": [0.0, size[1] / 2.0, 0.0], "size": size, "voxel_size": voxel_size},
        "sources": [
            {**inlet, "field": "density", "value": 0.85},
            {**inlet, "field": "temperature", "value": 3200.0},
            {**inlet, "field": "fuel", "value": 2.1},
        ],
        "cooling_rate": 2.3,
        "burn_rate": 5.2,
        "soot_yield": 0.35,
        "buoyancy": 0.0028,
        "shaping": {
            "turbulence": {
                "swirl_size": 0.45,
                "amplitude": 2.2,
                "threshold_field": "density",
                "threshold": 0.01,
            }
        },
        "boundary": "closed",
        "expansion": 0.0,
    })
    next(n for n in scene["nodes"] if n.get("name") == "fire_volume")["materials"] = ["fire_look"]

    # Embers born from the hot flame core, riding the smoke plume and cooling as they rise.
    fields = smoke_field_inputs("fire")
    scene = sim_build(scene, "particles", {
        "name": "embers",
        "dt": "1/120",
        "rate": 900,
        "lifetime": 2.0,
        "velocity": [0.0, 0.25, 0.0],
        "gravity": [0.0, -0.32, 0.0],
        "drag": 0.45,
        "collider": {"object": 10, "response": collider_response},
        "source": {
            "program": "ember_source",
            "inputs": {
                **fields,
                "box_center": [0.0, 0.36, 0.0],
                "box_size": [0.64, 0.60, 0.64],
                "min_flame": 0.05,
                "min_temp": 480.0,
                "size_range": [0.0012, 0.0029],
                "temp_range": [1400.0, 2100.0],
                "lift": 0.35,
                "jitter": 0.45,
                "emission_scale": 1.0,
            },
        },
        "force": {
            "program": "ember_force",
            "inputs": {
                "domain": {"buffer": "fire_domain"},
                "shape": {"buffer": "fire_shape"},
                "pages": {"buffer": "fire_page"},
                "flow": {"buffer": "fire_velocity_centred"},
                "drag_min": 2.2,
                "drag_max": 6.2,
                "curl_amp": 2.6,
                "curl_freq": 3.2,
                "curl_speed": 1.0,
                "crosswind": [0.16, 0.0, -0.05],
            },
        },
    })
    add_ember_material(scene, "embers", lifetime=2.0, cooling=0.95, strength=42.0)
    add_bloom_compositor(scene, threshold=1.6, strength=0.055)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--collider-response", choices=["stick", "die", "bounce"], default="stick")
    args = parser.parse_args()
    scene = build_scene(width=args.width, height=args.height, collider_response=args.collider_response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scene) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
