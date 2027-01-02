"""Shared helpers for pyro ember and spark showcase scenes."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def vork_bin():
    return os.environ.get("VORK_BIN", "vork")


def sim_build(scene, builder, options):
    """Run `vork sim <builder>` inline and return the expanded scene dict."""
    reply = subprocess.run(
        [vork_bin(), "sim", builder, "-", "--inline"],
        input=json.dumps({"scene": scene, "options": options}),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(reply.stdout)["scene"]


def read_shader(name):
    return (HERE / name).read_text(encoding="utf-8")


def smoke_field_inputs(smoke_name, *, flame=True, temperature=True, flow=True):
    """Build particle hook inputs targeting a sim/smoke solver's sparse/dense fields."""
    inputs = {
        "domain": {"buffer": f"{smoke_name}_domain"},
        "shape": {"buffer": f"{smoke_name}_shape"},
        "pages": {"buffer": f"{smoke_name}_page"},
    }
    if flame:
        inputs["flame"] = {"buffer": f"{smoke_name}_flame"}
    if temperature:
        inputs["temperature"] = {"buffer": f"{smoke_name}_temperature"}
    if flow:
        inputs["flow"] = {"buffer": f"{smoke_name}_velocity_centred"}
    return inputs


def add_bloom_compositor(scene, *, threshold=0.85, strength=0.22):
    """Attach a 6-level physical std/bloom compositor pyramid for glowing embers/sparks."""
    scene.setdefault("composition", {"space": "3d"})
    scene["composition"]["compositor"] = [
        {"name": "b0", "resolution": 0.5, "material": {"program": "std/bloom", "inputs": {
            "stage": "prepare", "original": {"channel": "color"}, "divisor": 2,
            "threshold": threshold, "strength": strength}}},
        {"name": "b1", "resolution": 0.25, "material": {"program": "std/bloom", "inputs": {
            "stage": "downsample", "source": {"step": "b0"}, "karis": True}}},
        {"name": "b2", "resolution": 0.125, "material": {"program": "std/bloom", "inputs": {
            "stage": "downsample", "source": {"step": "b1"}}}},
        {"name": "b3", "resolution": 0.0625, "material": {"program": "std/bloom", "inputs": {
            "stage": "downsample", "source": {"step": "b2"}}}},
        {"name": "b4", "resolution": 0.03125, "material": {"program": "std/bloom", "inputs": {
            "stage": "downsample", "source": {"step": "b3"}}}},
        {"name": "b5", "resolution": 0.015625, "material": {"program": "std/bloom", "inputs": {
            "stage": "downsample", "source": {"step": "b4"}}}},
        {"name": "u4", "resolution": 0.03125, "material": {"program": "std/bloom", "inputs": {
            "stage": "upsample", "source": {"step": "b5"}, "fine": {"step": "b4"}}}},
        {"name": "u3", "resolution": 0.0625, "material": {"program": "std/bloom", "inputs": {
            "stage": "upsample", "source": {"step": "u4"}, "fine": {"step": "b3"}}}},
        {"name": "u2", "resolution": 0.125, "material": {"program": "std/bloom", "inputs": {
            "stage": "upsample", "source": {"step": "u3"}, "fine": {"step": "b2"}}}},
        {"name": "u1", "resolution": 0.25, "material": {"program": "std/bloom", "inputs": {
            "stage": "upsample", "source": {"step": "u2"}, "fine": {"step": "b1"}}}},
        {"name": "u0", "resolution": 0.5, "material": {"program": "std/bloom", "inputs": {
            "stage": "upsample", "source": {"step": "u1"}, "fine": {"step": "b0"}}}},
        {"material": {"program": "std/bloom", "inputs": {
            "original": {"channel": "color"}, "source": {"step": "u0"},
            "levels": 6, "threshold": threshold, "strength": strength}}},
    ]


def streak_prism_geometry():
    """Closed tapered triangular prism along local +Z for spark streaks."""
    ring = [(math.cos(i * math.tau / 3.0) * 0.5, math.sin(i * math.tau / 3.0) * 0.5)
            for i in range(3)]
    positions = [[x * taper, y * taper, z] for z, taper in [(0.0, 1.0), (1.0, 0.65)] for x, y in ring]
    indices = [0, 2, 1, 3, 4, 5]
    for i in range(3):
        j = (i + 1) % 3
        indices.extend((i, j, i + 3, j, j + 3, i + 3))
    return {
        "attributes": {"POSITION": {"type": "vec3", "data": positions}},
        "indices": {"type": "u32", "data": indices},
    }


def add_ember_material(scene, particle_name, *, lifetime=2.0, cooling=0.85, strength=140.0):
    """Bind the physical blackbody cooling shader to `<particle_name>_points`."""
    prog = f"{particle_name}_ember_prog"
    mat = f"{particle_name}_ember_mat"
    scene.setdefault("programs", {})[prog] = {"source": read_shader("ember_surface.slang")}
    scene.setdefault("materials", {})[mat] = {
        "program": prog,
        "inputs": {
            "age": {"attribute": "age"},
            "temperature": {"attribute": "temperature"},
            "radiance": {"attribute": "radiance"},
            "lifetime": lifetime,
            "cooling": cooling,
            "strength": strength,
        },
    }
    node = next(n for n in scene["nodes"] if n.get("name") == f"{particle_name}_points")
    node["materials"] = [mat]


def add_spark_streaks(scene, particle_name, *, lifetime=0.9, cooling=1.85,
                      strength=420.0, width_scale=1.15, min_length=0.004):
    """Hide `<particle_name>_points` and attach a 3-segment curved streak instancer."""
    pos_buf = scene["buffers"][f"{particle_name}_position"]
    capacity = int(pos_buf["dims"][0])
    rows = capacity * 3

    # Hide default sphere node; the simulation solver keeps running and updating state.
    pts_node = next(n for n in scene["nodes"] if n.get("name") == f"{particle_name}_points")
    pts_node["visible"] = False

    buffers = scene["buffers"]
    state = scene["simulation"]["state"]
    prefix = f"{particle_name}_streak"
    owned = [
        ("prev_id", "u32", capacity),
        ("prev0", "vec3", capacity),
        ("prev1", "vec3", capacity),
        ("prev2", "vec3", capacity),
        ("translation", "vec3", rows),
        ("rotation", "vec4", rows),
        ("scale", "vec3", rows),
        ("heat", "vec4", rows),
    ]
    for col, ty, count in owned:
        buf_name = f"{prefix}_{col}"
        if col == "rotation":
            buffers[buf_name] = {"type": ty, "data": [[0.0, 0.0, 0.0, 1.0]] * count}
        else:
            buffers[buf_name] = {"type": ty, "dims": [count, 1, 1]}
        state.append(buf_name)

    prog_name = f"{prefix}_build"
    scene["programs"][prog_name] = {
        "source": read_shader("spark_streaks.slang"),
        "schedule": "simulation",
        "dispatch": capacity,
    }
    inputs = {
        "capacity": capacity,
        "width_scale": width_scale,
        "min_length": min_length,
    }
    for col in ("alive", "id", "position", "velocity", "age", "size", "temperature", "emission"):
        inputs[col] = {"buffer": f"{particle_name}_{col}"}
    for col, _, _ in owned:
        inputs[col] = {"buffer": f"{prefix}_{col}"}
    scene["materials"][prog_name] = {"program": prog_name, "inputs": inputs}
    scene["simulation"]["init"].append(prog_name)
    scene["simulation"]["steps"].append(prog_name)

    surf_prog = f"{prefix}_surface"
    surf_mat = f"{prefix}_mat"
    scene["programs"][surf_prog] = {"source": read_shader("spark_surface.slang")}
    scene["materials"][surf_mat] = {
        "program": surf_prog,
        "inputs": {
            "heat": {"attribute": "heat"},
            "lifetime": lifetime,
            "cooling": cooling,
            "strength": strength,
        },
    }
    geom_name = f"{prefix}_prism"
    scene.setdefault("geometry", {})[geom_name] = streak_prism_geometry()
    scene["nodes"].append({
        "type": "mesh",
        "name": f"{particle_name}_streaks",
        "geometry": geom_name,
        "materials": [surf_mat],
        "instances": {
            "attributes": {
                "TRANSLATION": f"{prefix}_translation",
                "ROTATION": f"{prefix}_rotation",
                "SCALE": f"{prefix}_scale",
                "heat": f"{prefix}_heat",
            }
        },
    })


def displaced_rock(seed, radius=0.12, rings=22, segs=28):
    """Organic smooth-shaded stone mesh."""
    verts = []
    indices = []
    for r in range(rings + 1):
        theta = math.pi * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(segs):
            phi = math.tau * s / segs
            nx, ny, nz = st * math.cos(phi), ct, st * math.sin(phi)
            n1 = math.sin(nx * 2.5 + seed) * math.cos(ny * 2.1 - seed * 0.7) * math.sin(nz * 2.7 + seed * 1.3)
            n2 = 0.08 * math.sin(nx * 5.3 - nz * 4.7 + seed * 2.1) * math.cos(ny * 4.9 + seed)
            rad = radius * (1.0 + 0.22 * n1 + n2)
            px, py, pz = nx * rad * 1.18, ny * rad * 0.68, nz * rad * 0.96
            if py < -radius * 0.34:
                py = -radius * 0.34 + (py + radius * 0.34) * 0.22
            verts.append([px, py, pz])
    for r in range(rings):
        for s in range(segs):
            ns = (s + 1) % segs
            a = r * segs + s
            b = r * segs + ns
            c = (r + 1) * segs + s
            d = (r + 1) * segs + ns
            if r > 0:
                indices.extend([a, c, b])
            if r < rings - 1:
                indices.extend([b, c, d])
    return {
        "attributes": {"POSITION": {"type": "vec3", "data": verts}},
        "indices": {"type": "u32", "data": indices},
    }


def rough_log(seed, length=0.78, radius=0.068, rings=24, segs=28):
    """Organic gnarled firewood log along local X."""
    verts = []
    indices = []
    for r in range(rings + 1):
        u = r / rings
        x = (u - 0.5) * length
        bend_y = 0.018 * math.sin(u * math.pi + seed)
        bend_z = 0.015 * math.cos(u * math.pi * 1.3 + seed * 2.1)
        taper = 1.0 - 0.14 * u
        for s in range(segs):
            phi = math.tau * s / segs
            bark = 1.0 + 0.09 * math.sin(phi * 5.0 + u * 8.0 + seed) + 0.05 * math.cos(phi * 9.0 - u * 13.0)
            rad = radius * taper * bark
            verts.append([x, bend_y + rad * math.cos(phi), bend_z + rad * math.sin(phi)])
    # Cap centers
    cap_l = len(verts)
    verts.append([-0.5 * length, 0.018 * math.sin(seed), 0.015 * math.cos(seed * 2.1)])
    cap_r = len(verts)
    verts.append([0.5 * length, 0.018 * math.sin(math.pi + seed), 0.015 * math.cos(math.pi * 1.3 + seed * 2.1)])
    for r in range(rings):
        for s in range(segs):
            ns = (s + 1) % segs
            a = r * segs + s
            b = r * segs + ns
            c = (r + 1) * segs + s
            d = (r + 1) * segs + ns
            indices.extend([a, b, c, b, d, c])
    for s in range(segs):
        ns = (s + 1) % segs
        indices.extend([cap_l, ns, s])
        base = rings * segs
        indices.extend([cap_r, base + s, base + ns])
    return {
        "attributes": {"POSITION": {"type": "vec3", "data": verts}},
        "indices": {"type": "u32", "data": indices},
    }


def write_scene_cli(build_scene, description):
    """Parse output path and resolution flags, build a scene, and write its JSON."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    scene = build_scene(width=args.width, height=args.height)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scene) + "\n", encoding="utf-8")
